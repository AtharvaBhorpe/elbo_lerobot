"""The Foxglove side of the workspace: the live twin plus buttons for every stage of the pipeline.

While no stage runs, both arms are shown as you move them by hand and nothing is written to a motor.
A button in the Foxglove layout calls a service here, which runs the same pixi task you would type:

  /pipeline/teleoperate  /pipeline/record  /pipeline/replay  /pipeline/train  /pipeline/rollout
  /pipeline/calibrate-follower  /pipeline/calibrate-leader  /pipeline/align-leader  /pipeline/answer
  /pipeline/next_episode  /pipeline/redo_episode  /pipeline/stop  /pipeline/release

The stage's output goes to /pipeline/log, its state to /pipeline/status, training numbers to /train/metrics.
After every stage that used the arms, and whenever the idle view opens the follower's bus, the follower's torque is read
(nothing is written). While a motor is on the status is "holding": nothing starts until a person supports the arm and
presses Release, the one action that makes a holding follower slack. Stop only ends the running stage; the server writes
nothing to a motor. The stage's own end does: Teleoperate and Record switch the follower's torque off when they end.

Usage: pixi run ui
"""

import ipaddress
import json
import os
import pty
import queue
import re
import select
import signal
import socket
import subprocess
import sys
import threading
import time
import tomllib
import traceback
from multiprocessing.connection import Listener
from pathlib import Path

import cv2
import foxglove
import numpy as np
import pandas as pd
from foxglove.channels import LogChannel
from foxglove.messages import Log, LogLevel, Timestamp
from foxglove.websocket import Capability, Service

from lerobot_robot_elbo import elbo_bus
from lerobot_robot_elbo.twin import RELAY_SOCKET, Twin, follower_record_path, load_record, ticks_to_radians
from backup_calibration import backup, calibration_repo, calibration_set
from datasets_hub import DATASETS, ensure_local, hub_calibration, is_pushed, require_account, upload_stamp
from robot_state import STAMP, calibration_identity, dataset_calibration, stamp_dataset, versions, video_codec
from serve_policy import NAME, check

# stage: does it use the arms. A stage's request fields and their defaults are its pixi task's arguments.
STAGES = {"teleoperate": True, "record": True, "replay": True, "train": False, "rollout": True,
          "calibrate-follower": True, "calibrate-leader": True, "align-leader": True}
CALIBRATES = {"calibrate-follower": "follower", "calibrate-leader": "leader"}  # stage: the arm whose new calibration is backed up
ANSWERED = set(CALIBRATES)  # the stages that ask questions (the calibrator's input()); align-leader asks none
ANSWER_LENGTH = 100  # characters of one answer; the server adds the newline
ESCALATE_AFTER = 2.0  # seconds after one stop signal before another Stop sends a harder one
RESTORE_WAIT = 15.0  # the same after Stop's Ctrl-C to a calibration: its restore of the previous calibration takes 5 to 10 s on a dead bus
# What to do when a calibration's restore may not have completed. The leader's motors cannot be compared with its record
# (align-leader moved their range), but Align leader writes its whole calibration again from that record.
# The calibrator's line for a verified restore; its partial form (beside RESTORE lines) names fewer joints and stops after them.
RESTORED = ("they are only if it printed \"Previous calibration restored and verified on <joints>. The servos' values from before "
            "this run are saved in <file>.\"")
RESTORE_CHECK = {"follower": "stop this server (on the robot computer: systemctl --user stop elbo-ui) "
                             "and run `pixi run -e {environment} check-arm follower`: it compares the motors with the record.",
                 "leader": "press Align leader: it writes the leader's calibration again from its record."}
EXEC_WAIT = 5.0  # seconds a new stage's child may take to exec before it is killed and the stage counts as not started
NEEDS_ACCOUNT = {"record", "replay", "rollout", "train"}  # stages whose task names $HF_USER
PREPARED = {"record", "replay", "rollout"}  # stages that look at a dataset before they start (see Pipeline.prepare)
UPLOAD_TIMEOUT = 60  # seconds the upload of a calibration stamp may take
PROMPT_WAIT = 0.3  # seconds of silence after which an unfinished line (a question from `input()`) is shown
# The follower goes slack only when Release is pressed while the status is "holding" and no stage runs.
HOLDING = "The rollout ended on its own. The follower is holding its position. Support it, then press Release."
FINISHED = "The rollout finished. The follower is holding its position. Support it, then press Release."
STOPPED = "Rollout stopped. The follower is holding its position. Support it, then press Release."
MOTORS_ON = "The follower's motors are on. It is holding its position. Support it, then press Release."
MOTORS_ENDED = "{stage} ended and the follower's motors are still on. It is holding its position. Support it, then press Release."
UNREAD_ENDED = ("{stage} ended and the follower's torque could not be read. It is counted as holding its position. "
                "Support it, then press Release.")
HOLD_STOP = "The follower is holding its position. Support it, then press Release."
STOPPING = "Stopping. The follower will hold its position. Support it, then press Release."
NOT_HOLDING = "The follower is not holding."
TASK_TEXT = re.compile(r"([A-Za-z0-9][A-Za-z0-9 .,_-]{0,199})?")  # the instruction goes between quotes in a shell command
NUMBERS = {"episodes": (1, 1000, True), "episode": (0, 100000, True), "duration": (1, 3600, False), "steps": (1, 1000000, True)}  # low, high, whole
CONFIG_EXIT = 78  # the server cannot start as configured (no calibration, a host that means every address): the unit does not restart it
SHUTDOWN_WAIT = 120  # seconds a server that is told to stop waits for the running stage to end; the unit's TimeoutStopSec is longer
LOOP_ERROR_PAUSE = 0.5  # seconds the main loop pauses after a turn that failed
SERVER = re.compile(r"[A-Za-z0-9][A-Za-z0-9.-]*")  # a Tailscale address or host name: it reaches the rollout's shell command


def task_table() -> dict:
    """The pixi tasks the stages run: the top-level ones and those of the arm and gpu features (train lives in gpu)."""
    manifest = tomllib.loads(Path("pixi.toml").read_text())
    features = manifest.get("feature", {})
    return {**manifest.get("tasks", {}), **features.get("arm", {}).get("tasks", {}), **features.get("gpu", {}).get("tasks", {})}


def environment_tasks(environment: str) -> set[str]:
    """The pixi tasks that `pixi run -e <environment>` finds: its features' tasks, and the top-level ones unless it leaves them out."""
    manifest = tomllib.loads(Path("pixi.toml").read_text())
    setting = manifest.get("environments", {}).get(environment, [])
    features, leaves_out_default = (setting, False) if isinstance(setting, list) else (setting.get("features", []), setting.get("no-default-feature", False))
    tasks = set() if leaves_out_default else set(manifest.get("tasks", {}))
    for feature in features:
        tasks |= set(manifest.get("feature", {}).get(feature, {}).get("tasks", {}))
    return tasks


def calibration_dir() -> Path:
    """Both arms' calibration (ELBO_CALIBRATION_DIR, set by pixi; default calibration/ in this workspace)."""
    return Path(os.environ.get("ELBO_CALIBRATION_DIR") or Path(__file__).parents[1] / "calibration")


def leader_record_path() -> Path:
    return calibration_dir() / "elbo_tool" / "leader.json"


TASKS = task_table()
RECORD_KEYS = {"next_episode": b"n", "redo_episode": b"r"}  # LeRobot reads these from the stage's terminal
ARMS = {
    "follower": (os.environ["ELBO_FOLLOWER_PORT"], follower_record_path()),
    "leader": (os.environ["ELBO_LEADER_PORT"], leader_record_path()),
}
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
METRIC = re.compile(r"(?<!\S)(\w+):([0-9.e+-]+)([KMB]?)(?=\s|$)")


def servo_before(arm: str) -> list[Path]:
    """The files the calibrator saved the arm's servo values to before it wrote, oldest first (their names carry the time)."""
    path = ARMS[arm][1]
    return sorted(path.parent.glob(f"{path.stem}.*.servo-before.json"))


def record_id(arm: str) -> str | None:
    """The identity of an arm's calibrator record, or None when there is none that can be read."""
    try:
        return calibration_identity(ARMS[arm][1])["id"]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def refuse_to_start(message: str) -> None:
    print(message, file=sys.stderr)
    raise SystemExit(CONFIG_EXIT)


def require_calibration(arms: dict) -> None:
    """Exit with a message that names the way out when no arm has a calibration record on this computer."""
    if not any(record.is_file() for _, record in arms.values()):
        refuse_to_start("No calibration on this computer. Run `pixi run restore-calibration`, or `pixi run calibrate-follower` for a new arm.")


def every_address(address: str) -> bool:
    """Whether a numeric address means "all addresses" (0.0.0.0, ::, or :: mapping 0.0.0.0)."""
    ip = ipaddress.ip_address(address.split("%")[0])
    return ip.is_unspecified or (ip.version == 6 and ip.ipv4_mapped is not None and ip.ipv4_mapped.is_unspecified)


def ui_host() -> str:
    """The address the server listens on (ELBO_UI_HOST, default this computer only). One that means every address is refused.

    The value is resolved first, as the server's bind would resolve it, so every spelling is caught ("0", "0x0", "::0", a name
    that resolves to 0.0.0.0). A name that does not resolve yet (Tailscale still starting) exits with a code the unit restarts.
    """
    host = os.environ.get("ELBO_UI_HOST") or "127.0.0.1"
    try:
        addresses = {info[4][0] for info in socket.getaddrinfo(host.strip("[]"), None, type=socket.SOCK_STREAM)}
    except (OSError, UnicodeError) as error:
        print(f"ELBO_UI_HOST={host} could not be resolved ({error}). Is Tailscale up?", file=sys.stderr)
        raise SystemExit(1) from None
    if any(every_address(address) for address in addresses):
        refuse_to_start(f"ELBO_UI_HOST={host} would listen on every address, and the server can move the arm. "
                        f"Set it to this computer's Tailscale address (`tailscale ip -4`).")
    return host


def stage_file() -> Path:
    """Names the running stage while there is one, so `pixi run update` can refuse: "<server pid> <stage>".

    In the workspace, which the service and an `update` from any shell both know, with or without XDG_RUNTIME_DIR.
    """
    return Path(__file__).parents[1] / ".elbo-ui.stage"


def stop_on_sigterm(signum, frame) -> None:
    """Stopping the service (SIGTERM, passed on by pixi) ends the server the way Ctrl-C does: the running stage is ended gently."""
    raise KeyboardInterrupt


STAGE_FILE = stage_file()


def check_name(name: str) -> None:
    if not NAME.fullmatch(name):
        raise ValueError(f"Invalid name {name!r}: use letters, digits, '_', '-' and '.', starting with a letter or digit.")


def number(field: str, value) -> int | float:
    """A typed number as a number: a sane size, no booleans, no text that only starts like one."""
    low, high, whole = NUMBERS[field]
    try:
        result = float(value) if not isinstance(value, bool) else None
    except (TypeError, ValueError):
        result = None
    if result is None or not low <= result <= high or (whole and result != int(result)):
        raise ValueError(f"Invalid {field} {value!r}: give {'a whole ' if whole else 'a '}number from {low} to {high}.")
    return int(result) if result == int(result) else result


def arguments(stage: str, request: dict) -> dict:
    """The pixi task's arguments by name, in the task's order: its defaults, the request, and what the UI decides."""
    values = {item["arg"]: item.get("default") for item in TASKS[stage].get("args", [])}
    decided = {"resume", "display"} & set(values)
    if unknown := set(request) - (set(values) - decided):  # a typo is refused, not silently dropped
        raise ValueError(f"{stage} takes {sorted(set(values) - decided) or 'no fields'}, not {sorted(unknown)}")
    values.update(request)
    if missing := [name for name, value in values.items() if value is None]:
        raise ValueError(f"{stage} needs {missing}")
    if "resume" in values:
        values["resume"] = False  # Pipeline.prepare sets it: a dataset that exists is continued; LeRobot refuses to overwrite one
    if "display" in values:
        values["display"] = False  # no Rerun window: Foxglove is the viewer
    # Whatever a connected client typed ends up in a shell command: check every field before anything is queued.
    if "name" in values:
        check_name(str(values["name"]))
    if stage == "train" and values["policy"] not in ("act", "diffusion", "smolvla"):
        raise ValueError(f"Invalid policy {values['policy']!r}: use act, diffusion or smolvla.")
    if "private" in values and str(values["private"]).lower() not in ("true", "false"):
        raise ValueError(f"Invalid private {values['private']!r}: use true or false.")
    if "private" in values:
        values["private"] = str(values["private"]).lower()  # what the shell command gets is exactly true or false
    if "task" in values and not TASK_TEXT.fullmatch(str(values["task"])):
        raise ValueError(f"Invalid task {values['task']!r}: use letters, digits, spaces and . , - _ only, starting with a letter or digit, "
                         f"at most 200 characters.")
    for field in NUMBERS.keys() & values.keys():
        if values[field] != "" or field != "steps":  # steps is empty when the task should pick the policy's own
            values[field] = number(field, values[field])
    if stage == "rollout":
        check(str(values["name"]), str(values["policy"]))  # act or smolvla, and a name that is one word of the command
        if not SERVER.fullmatch(str(values["server"])):
            raise ValueError(f"Invalid server {values['server']!r}: give the laptop's Tailscale address or name.")
    return values


def command(stage: str, values: dict) -> list[str]:
    environment = os.environ.get("PIXI_ENVIRONMENT_NAME", "default")
    # Under the service pixi is not on PATH; pixi tells its tasks where it is.
    return [os.environ.get("PIXI_EXE", "pixi"), "run", "-e", environment, stage, *(str(value).lower() if isinstance(value, bool) else str(value) for value in values.values())]


def torque_on(bus) -> bool:
    """Whether any motor on an open bus has its torque on: one read, nothing written. Raises when it cannot be read."""
    return any(bus.sync_read("Torque_Enable", normalize=False, num_retry=2).values())


def metrics(line: str) -> dict | None:
    """The numbers of a lerobot-train progress line, e.g. `step:2K smpl:16K ... loss:0.412 lr:1.0e-05`."""
    if "loss:" not in line:
        return None
    scale = {"": 1, "K": 1e3, "M": 1e6, "B": 1e9}
    return {name: float(number) * scale[unit] for name, number, unit in METRIC.findall(line)}


class Pipeline:
    def __init__(self):
        services = [Service(f"/pipeline/{name}", schema=foxglove.ServiceSchema(f"/pipeline/{name}"), handler=handler)
                    for name, handler in self.handlers().items()]
        self.host = ui_host()
        self.twin = Twin(host=self.host, capabilities=[Capability.Services], supported_encodings=["json"], services=services)
        self.log = LogChannel("/pipeline/log")
        self.twin.image("wrist_recorded", np.zeros((1, 1, 3), np.uint8))  # the topic exists before the first replay
        self.status = foxglove.Channel("/pipeline/status")
        self.train_metrics = foxglove.Channel("/train/metrics")
        self.requests: queue.Queue = queue.Queue()
        self.stage, self.pid, self.terminal, self.started, self.last_line = None, None, None, time.time(), ""
        self.stopping = False
        self.buses, self.camera = {}, None
        self.arms_lock = threading.RLock()  # the idle view's buses, against release() on a service thread
        self.pending, self.requested = False, ""  # a start was accepted and its stage is not running yet
        self.start_lock = threading.Lock()
        self.terminal_lock = threading.Lock()  # a write or a signal to the stage, against the stage's terminal closing
        self.stop_lock = threading.Lock()
        self.stop_steps, self.signalled_at = 0, 0.0  # how far Stop has gone with the running stage, and when it last did
        self.backing_up = False  # the calibration stage has ended; its backup is running
        self.record_before = None  # a calibrate stage's arm record identity when the stage started
        self.kept_before = []  # the calibrator's servo-before files that were there when a calibrate stage started
        self.network = ""  # the name of a dataset while it is looked for or downloaded before a stage, or its stamp is uploaded after one
        self.network_refusal = ""
        self.version = versions(Path(__file__).parents[1])
        self.pushed: dict[str, bool] = {}  # dataset name: is it fully on Hugging Face; the status reads this, it never asks the network
        self.episodes: dict[str, int] = {}  # dataset name: the last episode count that could be read
        self.complained = ""  # the last unexpected error that was logged, so one that repeats is logged once
        # A restart must not hide a powered follower. One that cannot be read now is unknown, not slack: the idle view reads it when it opens it.
        self.holding = bool(self.follower_torque_on())
        if self.holding:
            self.say(MOTORS_ON, LogLevel.Warning)
        self.refresh_pushed()
        threading.Thread(target=self.relay, daemon=True).start()

    # --- services: called on the server's thread, so they only check and queue ---

    def handlers(self) -> dict:
        def reply(text: str) -> bytes:
            return json.dumps({"message": text}).encode()

        def start(stage):
            def handler(request) -> bytes:
                if stage not in environment_tasks(os.environ.get("PIXI_ENVIRONMENT_NAME", "default")):
                    raise RuntimeError(f"{stage} is not available on this computer.")
                if stage in NEEDS_ACCOUNT:
                    require_account()
                fields = json.loads(request.payload or b"{}")
                if stage in CALIBRATES and fields.pop("confirm", None) != "RECALIBRATE":
                    raise RuntimeError(f"Recalibrating the {CALIBRATES[stage]} makes datasets and policies recorded with the current calibration "
                                       f"unusable on it. Send {{\"confirm\": \"RECALIBRATE\"}} to continue.")
                values = arguments(stage, fields)
                with self.start_lock:  # two laptops pressing at once: one gets in, the other is refused
                    self.check_not_backing_up()
                    if self.holding:
                        raise RuntimeError(HOLD_STOP)
                    if running := self.stage:  # read once: the reader thread may clear it
                        raise RuntimeError(f"{running} is running. Press Stop first.")
                    if self.pending:
                        raise RuntimeError(f"{self.requested} is starting.")
                    self.pending, self.requested = True, stage
                    if stage in PREPARED:  # a download can take minutes: not on the server's thread
                        threading.Thread(target=self.prepare, args=(stage, values), daemon=True).start()
                    else:
                        self.requests.put((stage, values))
                return reply(" ".join(command(stage, values)))
            return handler

        def key(name):
            def handler(request) -> bytes:
                self.check_not_backing_up()
                if self.stage != "record":
                    raise RuntimeError("Only while recording.")
                self.to_stage(RECORD_KEYS[name], "record")
                return reply(name)
            return handler

        def answer(request) -> bytes:
            self.check_not_backing_up()
            stage = self.stage
            if not stage:
                raise RuntimeError("Nothing is running.")
            if stage not in ANSWERED:
                raise RuntimeError(f"Answers go only to a calibration (Recalibrate follower or leader); {stage} is running.")
            try:
                fields = json.loads(request.payload or b"{}")
            except ValueError:
                fields = None
            text = fields.get("text") if isinstance(fields, dict) else None
            if not isinstance(text, str):
                raise RuntimeError('Send {"text": "<your answer>"}.')
            if len(text) > ANSWER_LENGTH:
                raise RuntimeError(f"An answer is at most {ANSWER_LENGTH} characters.")
            if not text.isprintable():
                raise RuntimeError("An answer is printable text only: no line breaks or control keys.")
            self.to_stage(text.encode() + b"\n", stage)
            return reply("Sent")

        def stop(request) -> bytes:
            """End the running stage. The server writes nothing to a motor; ending Teleoperate or Record lets the follower go slack
            (their own end switches its torque off), and after Rollout or Replay a held follower stays held until Release."""
            self.check_not_backing_up()
            stage = self.stage
            if self.holding and not stage:
                return reply(HOLD_STOP)
            if not stage:
                raise RuntimeError("Nothing is running.")
            with self.stop_lock:  # two presses at once count as one
                wait = RESTORE_WAIT if stage in CALIBRATES else ESCALATE_AFTER
                if self.stop_steps and time.monotonic() - self.signalled_at < wait:
                    return reply(f"{stage} was just told to stop. If it does not end, wait {wait:g} seconds "
                                 f"and press Stop once more to end it harder.")
                steps = ["finish", "interrupt", "terminate", "kill"] if stage == "record" else ["interrupt", "terminate", "kill"]
                step = steps[min(self.stop_steps, len(steps) - 1)]
                if step == "finish":  # "q" lets LeRobot save the episode and finish the dataset
                    self.stopping = True
                    self.to_stage(b"q", stage)
                else:
                    try:
                        self.interrupt(*{"interrupt": (signal.SIGINT,), "terminate": (signal.SIGCONT, signal.SIGTERM),
                                         "kill": (signal.SIGKILL,)}[step])
                    except ProcessLookupError:  # its processes are gone; the reader is about to reap it
                        raise RuntimeError(f"{stage} has already ended.") from None
                self.stop_steps += 1
                self.signalled_at = time.monotonic()
            held = " If the follower's motors stay on it holds its position: support it, then press Release."
            return reply({"finish": "Finishing the recording. Press Stop again to interrupt it.",
                          "interrupt": STOPPING if stage in ("rollout", "replay") else f"Interrupted {stage}" + (
                              f": the calibrator is putting the previous calibration back. Wait for it to end: pressing Stop again "
                              f"after {RESTORE_WAIT:g} seconds ends it harder and can cut the restore short." if stage in CALIBRATES else ""),
                          "terminate": f"{stage} did not end on Ctrl-C: sent it SIGTERM. If it does not end, press Stop once more to kill it."
                                       + (held if STAGES[stage] else ""),
                          "kill": f"Killed {stage}." + (held if STAGES[stage] else "")}[step])

        def release(request) -> bytes:
            """Let the follower go slack: only while it is holding and no stage runs. The person supports it first."""
            self.check_not_backing_up()
            # The one service that does serial I/O on the server's thread: bounded by the bus timeout and release()'s retries.
            self.release()  # raises, with the reason, when the follower is not holding or could not be released
            return reply("Released the follower")

        return {**{stage: start(stage) for stage in STAGES}, **{name: key(name) for name in RECORD_KEYS},
                "answer": answer, "stop": stop, "release": release}

    def check_not_backing_up(self) -> None:
        """Refuse while the pipeline is neither idle nor running a stage: a backup, a download or an upload is going on."""
        if self.backing_up:
            raise RuntimeError("Backing up the new calibration. Wait until it is done.")
        if self.network:
            raise RuntimeError(self.network_refusal)

    def to_stage(self, data: bytes, stage: str) -> None:
        """Write to the running stage's terminal; refused once the stage has ended (its terminal is closed and its number may be reused).

        The terminal is non-blocking: a stage that does not read its input gets a refusal, never a write that holds the lock Stop needs.
        `stage` names it in that refusal: the caller read it once, and self.stage may be cleared by then.
        """
        with self.terminal_lock:
            if self.terminal is None:
                raise RuntimeError("Nothing is running.")
            try:
                written = os.write(self.terminal, data)
            except BlockingIOError:
                written = 0
            if written < len(data):
                raise RuntimeError(f"{stage} is not reading its input" + (": only part of it was sent." if written else "; nothing was sent."))

    def interrupt(self, *signals: int) -> None:
        """Signal the running stage's process group (Ctrl-C by default); refused once the stage has ended (its process is reaped).
        Marks the stage as stopped by a person."""
        with self.terminal_lock:
            if self.pid is None:
                raise RuntimeError("Nothing is running.")
            self.stopping = True
            for number in signals or (signal.SIGINT,):
                os.killpg(self.pid, number)

    # --- a stage: one pixi task in its own terminal ---

    def prepare(self, stage: str, values: dict) -> None:
        """Get the stage's dataset onto this computer and warn about a calibration change, then queue the stage. Runs in its own thread."""
        try:
            name = values["name"]
            if stage in ("record", "replay"):
                self.network, self.network_refusal = f"downloading {name}", f"Downloading {name} from Hugging Face. Wait until it is done."
                try:
                    if not Path(DATASETS, name).is_dir():
                        self.say(f"Looking for {name} on Hugging Face...")
                    found = ensure_local(name, on_download=lambda: self.say(f"Downloading {name} from Hugging Face..."))
                finally:
                    self.network = ""
                if stage == "replay" and not found:
                    raise RuntimeError(f"There is no dataset {name} here or on Hugging Face.")
                if stage == "record":
                    values["resume"] = found  # an existing dataset is continued
                    if found and (codec := video_codec(Path(DATASETS, name))) and "264" not in codec:
                        raise RuntimeError(f"{name} was recorded with {codec} video and cannot be continued. Use a new name.")
            if warning := self.calibration_warning(name):
                self.say(warning, LogLevel.Warning)
        except Exception as error:
            self.say(f"{stage} did not start: {error}", LogLevel.Error)
            self.pending = False
            return
        self.requests.put((stage, values))

    def calibration_warning(self, name: str) -> str | None:
        """A sentence when the dataset was recorded with another calibration than the follower has now. No stamp, no warning."""
        root = Path(DATASETS, name)
        if root.is_dir():
            old = dataset_calibration(root)
        else:  # after free-space only the Hub has the stamp
            self.network, self.network_refusal = f"looking up {name}", f"Looking up {name} on Hugging Face. Wait until it is done."
            try:
                old = hub_calibration(name)
            finally:
                self.network = ""
        try:
            new = calibration_identity(ARMS["follower"][1])["id"]
        except (OSError, ValueError, KeyError):
            return None
        if old and old != new:
            return f"{name} was recorded with calibration {old}; the follower now has {new}. Motion may be offset."

    def stamp(self, name: str, upload: bool) -> None:
        """Note the follower's calibration in a dataset that was just recorded; when `upload`, add the note to its Hugging Face repository."""
        root = Path(DATASETS, name)
        try:
            if not (root / "meta/info.json").is_file():  # nothing was saved
                return
            if not (root / STAMP).exists():  # a dataset keeps its first stamp; it is uploaded again, in case an earlier upload failed
                stamp_dataset(root, calibration_identity(ARMS["follower"][1])["id"])
        except (OSError, ValueError, KeyError) as error:
            self.say(f"{name} was not stamped with the follower's calibration: {error}", LogLevel.Warning)
            return
        if not upload:
            return
        self.network, self.network_refusal = f"finishing {name}", f"Finishing {name}. Wait until it is done."
        try:
            failure = []

            def send():
                try:
                    upload_stamp(name)
                except Exception as error:
                    failure.append(error)

            sender = threading.Thread(target=send, daemon=True)
            sender.start()
            sender.join(UPLOAD_TIMEOUT)
            if sender.is_alive():
                failure.append(TimeoutError(f"no answer within {UPLOAD_TIMEOUT} s"))
        finally:
            self.network = ""
        if failure:  # LeRobot uploaded the dataset; only the note is missing there
            self.say(f"The calibration stamp of {name} is saved here but not on Hugging Face: {failure[0]}", LogLevel.Warning)

    def refresh_pushed(self) -> None:
        """Ask the Hub, in the background, which local datasets are fully uploaded."""
        def work():
            self.pushed = {info.parts[1]: is_pushed(info.parts[1]) for info in Path(DATASETS).glob("*/meta/info.json")}
        self.refresher = threading.Thread(target=work, daemon=True)
        self.refresher.start()

    def run(self, stage: str, values: dict) -> None:
        argv = command(stage, values)
        if STAGES[stage]:
            self.close_arms()  # the stage needs both ports and the camera
        self.say(f"$ {' '.join(argv)}")
        self.replaying = (values.get("name"), values.get("episode"))  # for play_recorded
        self.record_before = record_id(CALIBRATES[stage]) if stage in CALIBRATES else None
        self.kept_before = servo_before(CALIBRATES[stage]) if stage in CALIBRATES else []
        execed, exec_done = os.pipe()  # close-on-exec: the child's copy closes when it execs or exits
        started, pid = False, None
        try:
            pid, self.terminal = pty.fork()
            self.pid = pid
            if self.pid == 0:  # the child: it becomes the stage or exits, never goes on as a copy of this server
                try:
                    os.execvp(argv[0], argv)
                except BaseException as error:
                    os.write(2, f"{argv[0]} did not start: {error}\n".encode())
                finally:
                    os._exit(127)
            os.close(exec_done)
            exec_done = None
            # Stop may signal the stage once it counts as running: before its exec a Ctrl-C would be lost in this copy of Python
            if not select.select([execed], [], [], EXEC_WAIT)[0]:
                raise RuntimeError(f"it had not started its program after {EXEC_WAIT:g} s, so it was killed")
            os.read(execed, 1)
            started = True
        finally:
            os.close(execed)
            if exec_done is not None:
                os.close(exec_done)
            if not started and pid:  # it had not exec'd, so it ran nothing; no stage may run on without this server
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
                os.close(self.terminal)
                self.pid = self.terminal = None
        os.set_blocking(self.terminal, False)  # see to_stage and read_output
        self.stop_steps, self.signalled_at = 0, 0.0
        self.started, self.stopping, self.stage = time.time(), False, stage
        self.pending = False
        try:
            STAGE_FILE.write_text(f"{os.getpid()} {stage}\n")
        except OSError as error:  # only `update` reads it
            self.complain("Writing the stage file", error)
        threading.Thread(target=self.read_output, args=(stage,), daemon=True).start()

    def read_output(self, stage: str) -> None:
        """Show the stage's output until its terminal closes, then do its end bookkeeping, which always runs."""
        try:
            self.pump_output(stage)
        except Exception as error:
            self.complain("Reading the stage's output", error)
            self.drain()  # the stage must not block on a full terminal while it is waited for
        finally:
            self.finish(stage)

    def drain(self) -> None:
        while True:
            try:
                if select.select([self.terminal], [], [], 1)[0] and not os.read(self.terminal, 65536):
                    return
            except BlockingIOError:
                continue
            except OSError:
                return

    def pump_output(self, stage: str) -> None:
        pending = b""
        while True:
            if not select.select([self.terminal], [], [], PROMPT_WAIT if pending else 1)[0]:
                if not pending:
                    continue
                lines, data = [pending], b"-"  # a question waits for its answer: show it now
                pending = b""
            else:
                try:
                    data = os.read(self.terminal, 65536)
                except BlockingIOError:  # the terminal is non-blocking (see to_stage): nothing after all
                    continue
                except OSError:  # the stage closed its terminal
                    data = b""
                *lines, pending = (pending + data).replace(b"\r", b"\n").split(b"\n")
                if not data:
                    lines = [pending]
            for line in lines:
                try:  # one line that cannot be handled must not end the reader
                    if text := ANSI.sub("", line.decode(errors="replace")).strip():
                        self.say(text)
                        if stage == "train" and (numbers := metrics(text)):
                            self.train_metrics.log(numbers)
                except Exception as error:
                    self.complain("Showing a line of the stage's output", error)
            if not data:
                break

    def finish(self, stage: str) -> None:
        """The end of a stage: reap it, read the follower's torque, back up, stamp. Whatever fails, the server is free afterwards."""
        try:
            try:
                _, code = os.waitpid(self.pid, 0)
            except ChildProcessError:  # reaped elsewhere: its exit status is lost
                code = 1 << 8
            with self.terminal_lock:  # from here no write or signal can reach the dead stage
                try:
                    os.close(self.terminal)
                except OSError:
                    pass
                self.terminal = self.pid = None
                # The calibrator can commit and still exit 1 (its last torque-off failed): back up what it wrote, whatever the code.
                record = record_id(CALIBRATES[stage]) if stage in CALIBRATES else None
                recalibrated = self.backing_up = record is not None and record != self.record_before
                stopped = self.stopping
            exit_code = os.waitstatus_to_exitcode(code)
            note, level = "", LogLevel.Error if code else LogLevel.Info
            # A restore happened only if the calibrator did not commit: the record is there and the same as before.
            if stage in CALIBRATES and record is not None and record == self.record_before:
                check = RESTORE_CHECK[CALIBRATES[stage]].format(environment=os.environ.get("PIXI_ENVIRONMENT_NAME", "robot"))
                if exit_code == 4:
                    note = ": the restore of the previous calibration did not complete; the calibrator's lines above name the joints. "
                    note += f"Before anything else, {check}"
                elif exit_code == -2:  # pixi turns the calibrator's 130 (Ctrl-C, restore verified or nothing written) into SIGINT
                    note = (": the calibration was stopped. The calibrator's lines above say whether the previous values are back "
                            f"({RESTORED}). If they are not, {check}")
                    level = LogLevel.Warning
                elif exit_code < 0:  # Stop's SIGTERM or kill: the restore may have been cut short
                    note = (f": the restore of the previous calibration may not have completed ({RESTORED}). Before anything else, {check}")
            elif stage == "align-leader" and exit_code < 0:
                note = ": the leader may be half written. Press Align leader again before you teleoperate."
            self.say(f"{stage} ended" + (f" with exit code {exit_code}{note}" if code else ""), level)
            if STAGES[stage]:
                self.check_hold(stage, code, stopped)
            if stage in CALIBRATES and record is None and self.record_before is not None:
                arm, path = CALIBRATES[stage], ARMS[CALIBRATES[stage]][1]
                self.say(f"{path} is missing or cannot be read: the calibrator was stopped while it replaced it. "
                         f"The old one is {path.stem}.<time>.previous.json in {path.parent}. The motors may hold the values "
                         f"just written, which no record describes: calibrate the {arm} again.", LogLevel.Error)
            if stage in CALIBRATES and record is None and self.record_before is None and code:  # a first calibration
                arm = CALIBRATES[stage]
                kept = [p for p in servo_before(arm) if p not in self.kept_before]  # by name: file times lag the clock
                self.say(f"No {arm} calibration was saved: calibrate the {arm} again before you use it."
                         + (f" {kept[-1]} holds the servos' values from before the run." if kept else ""), LogLevel.Error)
            if stage == "calibrate-leader" and recalibrated and code:  # the calibrator committed; the alignment after it may not have
                self.say("The leader may not be aligned to the follower: press Align leader before you teleoperate.", LogLevel.Warning)
            if stage == "calibrate-follower" and recalibrated:
                self.say("Now press Align leader, so the leader fits the new follower calibration.")
            if recalibrated:  # last, so the status's last line says whether the backup worked
                self.back_up(CALIBRATES[stage])
            if stage == "record":  # a recording whose upload failed still carries its calibration
                self.stamp(self.replaying[0], upload=not code)
        except Exception as error:
            self.complain(f"Ending {stage}", error)
        finally:
            self.backing_up = False
            self.stage = None  # the main loop takes the arms back
            STAGE_FILE.unlink(missing_ok=True)
            self.refresh_pushed()

    def complain(self, doing: str, error: BaseException) -> None:
        """Log an unexpected error once, to the log panel and the journal; the same error again is not logged again."""
        message = f"{doing} failed: {type(error).__name__}: {error}"
        if message == self.complained:
            return
        self.complained = message
        traceback.print_exception(error, file=sys.stderr)
        try:
            self.say(message, LogLevel.Error)
        except Exception:
            pass

    def back_up(self, arm: str) -> None:
        """Copy the new calibration to the private repository; a failure is logged and leaves it saved on this computer only."""
        try:
            set_name, repo = calibration_set(), calibration_repo()
            identity = calibration_identity(ARMS[arm][1])["id"]
            backup(repo, set_name, Path(__file__).parents[1], calibration_dir())
        except (Exception, SystemExit) as error:  # the backup module exits for an unset ELBO_SET, a bad set name or a missing repository
            self.say(f"The new {arm} calibration is saved on this computer but NOT backed up: {error}", LogLevel.Error)
        else:
            self.say(f"The new {arm} calibration {identity} is backed up.")

    def say(self, text: str, level=LogLevel.Info) -> None:
        self.last_line = text
        self.log.log(Log(timestamp=Timestamp.from_epoch_secs(time.time()), level=level, message=text, name=self.stage or "ui"))

    def relay(self) -> None:
        """A stage that uses the follower sends its poses and camera images here (see Relay in twin.py)."""
        Path(RELAY_SOCKET).unlink(missing_ok=True)
        with Listener(RELAY_SOCKET) as listener:
            while True:
                with listener.accept() as connection:
                    if self.stage == "replay":  # the follower is connected: the episode starts now
                        self.replay_started = time.time()
                        threading.Thread(target=self.play_recorded, args=self.replaying, daemon=True).start()
                    try:
                        while True:
                            method, *args = connection.recv()
                            getattr(self.twin, method)(*args)
                    except (EOFError, OSError):
                        pass

    def play_recorded(self, name: str, episode: str) -> None:
        """During a replay, show the episode's recorded video on /camera/<camera>_recorded, beside the live camera."""
        root = Path("datasets", name)
        info = json.loads((root / "meta/info.json").read_text())
        row = pd.concat(pd.read_parquet(file) for file in sorted(root.glob("meta/episodes/*/*.parquet")))
        row = row[row.episode_index == int(episode)].iloc[0]
        players = {}
        for key, feature in info["features"].items():
            if feature["dtype"] == "video":
                video = root / info["video_path"].format(video_key=key, chunk_index=row[f"videos/{key}/chunk_index"],
                                                         file_index=row[f"videos/{key}/file_index"])
                start, end = row[f"videos/{key}/from_timestamp"], row[f"videos/{key}/to_timestamp"]
                # ffmpeg, because OpenCV here cannot decode the datasets' AV1 video
                players[key] = (feature["shape"], subprocess.Popen(
                    ["ffmpeg", "-v", "error", "-ss", str(start), "-t", str(end - start), "-i", str(video),
                     "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE))
        try:
            for frame in range(int(row.length)):
                for key, ((height, width, _), player) in players.items():
                    data = player.stdout.read(height * width * 3)
                    if self.stage != "replay" or len(data) < height * width * 3:
                        return
                    self.twin.image(f"{key.split('.')[-1]}_recorded", np.frombuffer(data, np.uint8).reshape(height, width, 3))
                time.sleep(max(0, self.replay_started + (frame + 1) / info["fps"] - time.time()))
        finally:
            for _, player in players.values():
                player.kill()

    def check_hold(self, stage: str, code: int, stopped: bool) -> None:
        """After a stage that used the arms: one read of the follower's torque. Any motor on, or no answer: it holds until Release.

        LeRobot switches the torque on in connect(); a stage that dies before its disconnect() (killed, the leader's cable lost,
        configure() failing midway) leaves it on, and a rollout or replay leaves it on by design.
        """
        try:
            on = self.follower_torque_on()
        except Exception:  # whatever went wrong, the follower is not known to be slack
            on = None
        if on is False:  # off everywhere: the stage switched it off, or never on (e.g. no policy server)
            return
        self.holding = True
        if stage == "rollout":
            self.say(STOPPED if stopped else HOLDING if code else FINISHED, LogLevel.Warning)
        else:
            self.say((MOTORS_ENDED if on else UNREAD_ENDED).format(stage=stage), LogLevel.Warning)

    def follower_torque_on(self) -> bool | None:
        """Whether a follower motor has its torque on: one read, nothing written. None when it cannot be read."""
        bus = elbo_bus(ARMS["follower"][0], {})
        try:
            bus.connect(handshake=False)
            return torque_on(bus)
        except Exception:
            return None
        finally:
            bus.disconnect(disable_torque=False)

    def release(self) -> None:
        """Switch the follower's torque off, so it goes slack. Only while holding and no stage runs; on failure it raises and it keeps holding."""
        with self.arms_lock:
            if not self.holding or self.stage:
                raise RuntimeError(NOT_HOLDING)
            self.close_arms()  # the idle view lets go of the port; it opens it again on its next frame
            bus = elbo_bus(ARMS["follower"][0], {})
            step = "connect"
            try:
                bus.connect(handshake=False)
                step = "disable"
                bus.disable_torque(num_retry=5)
            except Exception as error:
                reason = ("its bus could not be opened" if step == "connect"
                          else "its motors did not answer, so they may have no power")
                failure = (f"The follower could not be released: {reason} ({error}). It is still counted as holding until it can be read. "
                           f"Support it and press Release again.")
                self.say(failure, LogLevel.Error)
                raise RuntimeError(failure) from error
            finally:
                bus.disconnect(disable_torque=False)
            self.holding = False
        self.say("The follower is released.")

    # --- the arms by hand, whenever no stage holds them ---

    def open_arms(self) -> None:
        """Open both arms and the camera for the idle view, and read the follower's torque once (nothing is written).

        A follower that cannot be read raises: its state stays as it was until a later opening reads it.
        """
        for arm, (port, record) in ARMS.items():
            if record.is_file():
                bus = elbo_bus(port, {})
                self.buses[arm] = (bus, load_record(record))  # closed by close_arms() if what follows fails
                bus.connect(handshake=False)
                if arm == "follower":
                    self.note_torque(torque_on(bus))
        self.camera = cv2.VideoCapture(os.environ["ELBO_WRIST_CAM"])

    def note_torque(self, on: bool) -> None:
        """What the idle view read: a powered follower holds; a slack one counted as holding (its read had failed) is free again."""
        if on and not self.holding:
            self.holding = True
            self.say(MOTORS_ON, LogLevel.Warning)
        elif not on and self.holding:
            self.holding = False
            self.say("The follower's motors are off. It is slack and no longer counted as holding.")

    def close_arms(self) -> None:
        with self.arms_lock:
            for bus, _ in self.buses.values():
                bus.disconnect(disable_torque=False)
            if self.camera:
                self.camera.release()
            self.buses, self.camera = {}, None

    def show_arms(self) -> None:
        with self.arms_lock:
            if not self.camera:
                self.open_arms()
            for arm, (bus, record) in self.buses.items():
                self.twin.pose(arm, ticks_to_radians(bus.sync_read("Present_Position", normalize=False, num_retry=2), record))
            ok, frame = self.camera.read()  # paces the loop at the camera's 30 fps
        if ok:
            self.twin.image("wrist", cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        else:
            time.sleep(1 / 30)

    def dataset_list(self) -> dict:
        """name: {episodes, pushed}. LeRobot rewrites meta/info.json in place while it records: a file that cannot be read
        right now keeps the last count that could be."""
        datasets = {}
        for info in Path("datasets").glob("*/meta/info.json"):
            name = info.parts[1]
            try:
                episodes = json.loads(info.read_text())["total_episodes"]
            except (OSError, ValueError, TypeError, KeyError):
                episodes = self.episodes.get(name)
            else:
                self.episodes[name] = episodes
            datasets[name] = {"episodes": episodes, "pushed": self.pushed.get(name, False)}
        return datasets

    def status_message(self) -> dict:
        """What /pipeline/status says. It cannot raise: every part that reads a file has its own fallback."""
        stage = self.stage
        try:
            datasets = self.dataset_list()
        except Exception:
            datasets = {}
        try:
            identity = calibration_identity(ARMS["follower"][1])
        except Exception:  # no record, or one that is damaged: the status still goes out
            identity = {"id": "", "date": None}
        try:
            trained = sorted(path.parts[2] for path in Path("outputs/train").glob("*/checkpoints/last"))
        except Exception:
            trained = []
        return {
            "stage": "backing up the new calibration" if self.backing_up else self.network or stage or ("holding" if self.holding else "idle"),
            "holding": self.holding,
            "seconds": round(time.time() - self.started) if stage else 0,
            "last_line": self.last_line,
            "datasets": datasets,  # name: {episodes, pushed}
            "trained": trained,
            "version": self.version,
            "calibration": identity,
        }

    def publish_status(self) -> None:
        self.status.log(self.status_message())

    def loop(self) -> None:
        print(f"Open Foxglove with `pixi run foxglove` (ws://{self.host}:8765). Ctrl-C to stop.")
        self.published = 0.0
        try:
            while True:
                try:
                    self.turn()
                except Exception as error:  # one bad turn must not end the server, nor the stage it runs
                    self.complain("A turn of the main loop", error)
                    time.sleep(LOOP_ERROR_PAUSE)
        except KeyboardInterrupt:  # Ctrl-C, or SIGTERM when the service is stopped (stop_on_sigterm): a deliberate shutdown
            pass
        finally:
            self.shut_down()

    def turn(self) -> None:
        """One turn of the main loop: start a queued stage, show the arms while no stage has them, publish the status."""
        stage = self.stage  # read once: the reader thread may clear it at any moment
        if not stage and not self.requests.empty():
            stage, values = self.requests.get()
            if self.holding:  # the idle view found the follower powered after the start was accepted
                self.pending = False
                self.say(f"{stage} did not start: {HOLD_STOP}", LogLevel.Warning)
            else:
                try:
                    self.run(stage, values)
                except Exception as error:
                    self.pending = False
                    self.say(f"{stage} did not start: {error}", LogLevel.Error)
            stage = self.stage
        if stage and STAGES[stage]:
            time.sleep(0.05)  # the stage has the arms and shows them through the relay
        else:
            try:
                self.show_arms()
            except Exception as error:  # e.g. a port still held for a moment after a stage
                self.close_arms()
                self.last_line = f"Arms not readable: {error}"
                time.sleep(1)
        if time.time() - self.published > 0.5:
            self.published = time.time()
            self.publish_status()

    def shut_down(self) -> None:
        """End the running stage the gentle way (a recording finishes and uploads), wait for it, bounded, then stop the server.

        A stage already told to stop (Stop's "q" or Ctrl-C) is not told again. The wait also covers a stage whose process has ended
        while its end steps run (torque read, calibration backup, stamp upload). Nothing is written to a motor here: a rollout or
        replay leaves the follower holding, and the next start finds it powered.
        """
        asked_again = []  # first thing: a second Ctrl-C or SIGTERM from here on is logged by the wait, never raised
        main = threading.current_thread() is threading.main_thread()  # only the main thread may change signal handlers
        previous = {number: signal.signal(number, lambda number, frame: asked_again.append(number))
                    for number in (signal.SIGINT, signal.SIGTERM)} if main else {}
        try:
            stage = self.stage
            if stage:
                self.say(f"The server is stopping: ending {stage} (waiting up to {SHUTDOWN_WAIT} s).", LogLevel.Warning)
                try:
                    if not self.stopping:
                        if stage == "record":
                            self.stopping = True
                            self.to_stage(b"q", stage)
                        else:
                            self.interrupt()
                except (RuntimeError, ProcessLookupError):  # its process has ended; its end steps may still run
                    pass
                self.wait_for_stage(stage, asked_again)
        finally:
            self.close_arms()
            self.twin.stop()
            for number, handler in previous.items():
                signal.signal(number, handler)

    def wait_for_stage(self, stage: str, asked_again: list) -> None:
        """Wait, bounded, until the stage and its end steps are done. Another Ctrl-C or SIGTERM meanwhile (in asked_again) is logged."""
        deadline = time.monotonic() + SHUTDOWN_WAIT
        told = 0
        while self.stage and time.monotonic() < deadline:
            if len(asked_again) > told:
                told = len(asked_again)
                self.say(f"Asked again to stop: still waiting for {stage} to end (at most {deadline - time.monotonic():.0f} s more).",
                         LogLevel.Warning)
            time.sleep(0.05)
        if self.stage:
            self.say(f"{stage} did not end within {SHUTDOWN_WAIT} s.", LogLevel.Error)


if __name__ == "__main__":
    require_calibration(ARMS)
    signal.signal(signal.SIGTERM, stop_on_sigterm)
    Pipeline().loop()
