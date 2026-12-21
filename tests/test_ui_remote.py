"""The Foxglove server as the Pi runs it: bound to a chosen address, one stage at a time, no motor written while idle."""

import json
import os
import re
import shlex
import shutil
import signal
import sys
import threading
import time
import tomllib
from pathlib import Path

import numpy as np
import pytest
from conftest import wait_until
from foxglove.messages import CompressedImage

ROOT = Path(__file__).parent.parent


@pytest.fixture
def twin():
    return pytest.importorskip("lerobot_robot_elbo.twin")  # the arm plugin is not in the desk environment


def test_server_binds_to_the_configured_host(twin, monkeypatch):
    seen = {}
    monkeypatch.setattr(twin.foxglove, "start_server", lambda **options: seen.update(options) or object())
    twin.Twin(host="100.64.0.7")
    assert seen["host"] == "100.64.0.7"


def test_server_binds_to_this_computer_only_by_default(twin, monkeypatch):
    seen = {}
    monkeypatch.setattr(twin.foxglove, "start_server", lambda **options: seen.update(options) or object())
    twin.Twin()
    assert seen["host"] == "127.0.0.1"


def test_camera_frames_are_sent_as_jpeg(twin, monkeypatch):
    logged = []

    class Channel:
        def __init__(self, topic):
            self.topic = topic

        def has_sinks(self):
            return True

        def log(self, message):
            logged.append(message)

    monkeypatch.setattr(twin.foxglove, "start_server", lambda **options: object())
    monkeypatch.setattr(twin, "CompressedImageChannel", Channel)
    t = twin.Twin()
    t.image("wrist", np.zeros((480, 640, 3), np.uint8))
    sent = logged[0].encode()  # the message has no getters: look at its serialized form
    assert isinstance(logged[0], CompressedImage) and b"jpeg" in sent and b"\xff\xd8" in sent and len(sent) < 100_000


def test_second_start_is_refused_before_the_first_runs(pipeline):
    pipeline.call("teleoperate", {})
    with pytest.raises(RuntimeError, match="is starting|is running"):
        pipeline.call("replay", {"name": "x", "episode": "0"})
    assert pipeline.requests.qsize() == 1


def test_a_stage_the_environment_lacks_is_refused(pipeline, monkeypatch):
    monkeypatch.setenv("PIXI_ENVIRONMENT_NAME", "robot")
    with pytest.raises(RuntimeError, match="train is not available on this computer."):
        pipeline.call("train", {"name": "x"})
    assert pipeline.requests.qsize() == 0 and not pipeline.pending
    pipeline.call("teleoperate", {})
    assert pipeline.requests.qsize() == 1


def test_idle_view_never_writes_to_a_motor(pipeline, fake_bus):
    pipeline.show_arms()
    assert set(fake_bus.calls) <= {"connect", "sync_read"}
    pipeline.close_arms()  # a stage takes the arms: the bus closes, and closing must not switch torque off
    assert set(fake_bus.calls) <= {"connect", "sync_read", "disconnect"}
    assert [kwargs for name, _, kwargs in fake_bus.call_args if name == "disconnect"] == [{"disable_torque": False}] * 2


def test_stage_survives_with_no_client(pipeline):
    pipeline.run_fake("train", child=["sleep", "1"])
    assert pipeline.stage == "train"  # no client is connected at any point in this test
    pipeline.wait_idle()
    assert pipeline.wait_for_log("train ended")


def test_status_carries_version_and_calibration(pipeline):
    status = pipeline.status_message()
    assert set(status["version"]) == {"elbo_lerobot", "elbo"} and len(status["calibration"]["id"]) == 8


def test_status_without_a_follower_record_still_goes_out(pipeline, tmp_path):
    (tmp_path / "elbo_tool/elbo.json").unlink()
    assert pipeline.status_message()["calibration"] == {"id": "", "date": None}


def test_service_unit_runs_the_robot_environment():
    unit = (ROOT / "deploy/elbo-ui.service").read_text()
    assert "pixi run -e robot ui" in unit and "Restart=on-failure" in unit and "0.0.0.0" not in unit
    assert "WorkingDirectory=%h/Projects/elbo_lerobot" in unit and "WantedBy=default.target" in unit


def unit_settings() -> dict:
    lines = (ROOT / "deploy/elbo-ui.service").read_text().splitlines()
    return dict(line.split("=", 1) for line in lines if "=" in line and not line.startswith("#"))


def test_the_service_finds_pixi_for_the_stages_it_starts():
    assert unit_settings()["Environment"] == "PATH=%h/.pixi/bin:/usr/local/bin:/usr/bin:/bin"


def test_stopping_the_service_lets_the_server_end_the_stage_gently(ui):
    settings = unit_settings()
    assert settings["KillMode"] == "mixed"  # SIGTERM to pixi, which passes it to the server; never straight to LeRobot
    assert int(settings["TimeoutStopSec"]) > ui.SHUTDOWN_WAIT + 30


def test_a_server_that_cannot_start_is_not_restarted_every_few_seconds(ui):
    assert ui.CONFIG_EXIT not in (0, 1, 2) and unit_settings()["RestartPreventExitStatus"] == str(ui.CONFIG_EXIT)


def test_the_stages_run_the_pixi_that_runs_the_server(ui, monkeypatch):
    monkeypatch.setenv("PIXI_EXE", "/home/someone/.pixi/bin/pixi")
    assert ui.command("teleoperate", {})[0] == "/home/someone/.pixi/bin/pixi"
    monkeypatch.delenv("PIXI_EXE")
    assert ui.command("teleoperate", {})[0] == "pixi"


@pytest.fixture
def names(ui, monkeypatch):
    """Host names resolve here, not through the network: name: its addresses."""
    table = {"robot.tail1234.ts.net": ["100.64.0.7"], "everywhere.example": ["0.0.0.0"], "both.example": ["100.64.0.7", "::"]}
    resolve = ui.socket.getaddrinfo

    def getaddrinfo(host, *args, **kwargs):
        if host in table:
            return [(ui.socket.AF_INET6 if ":" in address else ui.socket.AF_INET, ui.socket.SOCK_STREAM, 6, "", (address, 0))
                    for address in table[host]]
        if host.endswith(".example") or host.endswith(".ts.net"):
            raise ui.socket.gaierror(ui.socket.EAI_NONAME, "Name or service not known")
        return resolve(host, *args, **kwargs)  # numeric addresses only: no lookup leaves this computer

    monkeypatch.setattr(ui.socket, "getaddrinfo", getaddrinfo)


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "[::]", "0:0:0:0:0:0:0:0", "0", "0.0", "0x0", "000.000.000.000", "::0", "[0::0]",
                                  "::ffff:0.0.0.0", "everywhere.example", "both.example"])
def test_a_host_that_means_every_address_is_refused(ui, names, monkeypatch, capsys, host):
    monkeypatch.setenv("ELBO_UI_HOST", host)
    with pytest.raises(SystemExit) as stop:
        ui.ui_host()
    assert stop.value.code == ui.CONFIG_EXIT and "every address" in capsys.readouterr().err


@pytest.mark.parametrize("host, expected", [("100.64.0.7", "100.64.0.7"), ("", "127.0.0.1"), ("robot.tail1234.ts.net", "robot.tail1234.ts.net"),
                                            ("127.0.0.1", "127.0.0.1"), ("::1", "::1")])
def test_a_specific_host_is_kept(ui, names, monkeypatch, host, expected):
    monkeypatch.setenv("ELBO_UI_HOST", host)
    assert ui.ui_host() == expected


def test_a_host_name_that_does_not_resolve_yet_is_retried_by_the_service(ui, names, monkeypatch, capsys):
    """At boot Tailscale's names may not resolve yet: exit with a code the unit restarts, not the configuration code."""
    monkeypatch.setenv("ELBO_UI_HOST", "later.ts.net")
    with pytest.raises(SystemExit) as stop:
        ui.ui_host()
    assert stop.value.code not in (0, ui.CONFIG_EXIT) and "later.ts.net" in capsys.readouterr().err


def test_no_calibration_exits_with_the_code_the_service_does_not_restart(ui, tmp_path, capsys):
    with pytest.raises(SystemExit) as stop:
        ui.require_calibration({"follower": ("p", tmp_path / "none.json")})
    assert stop.value.code == ui.CONFIG_EXIT and "restore-calibration" in capsys.readouterr().err


# --- one bad moment does not end the server ---


def test_a_dataset_info_being_rewritten_does_not_end_the_status(pipeline, datasets):
    make_dataset(datasets, "cube", episodes=4)
    assert pipeline.status_message()["datasets"]["cube"]["episodes"] == 4
    for text in ("", '{"total_epis', "[1, 2]", "null"):  # LeRobot rewrites it in place during a recording
        (datasets / "cube/meta/info.json").write_text(text)
        assert pipeline.status_message()["datasets"]["cube"]["episodes"] == 4  # the last count that could be read


def test_a_follower_record_that_is_not_an_object_does_not_end_the_status(pipeline, tmp_path):
    for text in ("[1, 2]", "null", '"text"'):
        (tmp_path / "elbo_tool/elbo.json").write_text(text)
        assert pipeline.status_message()["calibration"] == {"id": "", "date": None}


def test_the_status_cannot_raise(pipeline, ui, monkeypatch):
    def broken(*args):
        raise RuntimeError("anything")

    monkeypatch.setattr(ui, "calibration_identity", broken)
    monkeypatch.setattr(ui.Path, "glob", broken)
    status = pipeline.status_message()
    assert status["stage"] == "idle" and status["datasets"] == {} and status["trained"] == []


class Looks:
    """A request queue whose empty() raises `error` on the first `count` looks, then ends the loop as Ctrl-C would."""

    def __init__(self, count, error):
        self.count, self.error, self.looks = count, error, 0

    def empty(self):
        self.looks += 1
        if self.looks > self.count:
            raise KeyboardInterrupt
        raise self.error


def test_an_error_in_one_turn_of_the_loop_is_logged_once_and_the_loop_goes_on(pipeline, ui, monkeypatch):
    monkeypatch.setattr(ui, "LOOP_ERROR_PAUSE", 0.01)
    monkeypatch.setattr(pipeline.pipeline, "publish_status", lambda: None)
    queue = Looks(5, ValueError("boom"))
    monkeypatch.setattr(pipeline.pipeline, "requests", queue)
    pipeline.loop()
    assert queue.looks == 6 and sum("boom" in line for line in pipeline.lines) == 1


def test_a_stage_that_cannot_be_started_frees_the_server(pipeline, ui, monkeypatch):
    def broken(stage, values):
        raise OSError("out of ptys")

    monkeypatch.setattr(pipeline.pipeline, "run", broken)
    monkeypatch.setattr(pipeline.pipeline, "publish_status", lambda: None)
    pipeline.call("align-leader", {})
    monkeypatch.setattr(pipeline.pipeline, "requests", OneTurn(pipeline.requests))
    pipeline.loop()
    assert not pipeline.pending and pipeline.wait_for_log("align-leader did not start: out of ptys")


def test_an_error_handling_one_output_line_does_not_end_the_reader(pipeline, ui, monkeypatch):
    def broken(line):
        raise ValueError("bad metric")

    monkeypatch.setattr(ui, "metrics", broken)
    pipeline.run_fake("train", child=["sh", "-c", "echo step:1 loss:0.5; echo step:2 loss:0.4; echo done"])
    pipeline.wait_idle()
    assert pipeline.wait_for_log("done") and pipeline.wait_for_log("train ended") and sum("bad metric" in line for line in pipeline.lines) == 1


def test_an_error_after_a_stage_still_frees_the_server(pipeline, monkeypatch, datasets):
    def broken(name, upload):
        raise RuntimeError("stamp exploded")

    monkeypatch.setattr(pipeline.pipeline, "stamp", broken)
    pipeline.run_fake("record", child=["true"], values={"name": "cube"})
    pipeline.wait_idle()
    assert pipeline.wait_for_log("stamp exploded") and pipeline.status_message()["stage"] == "idle"
    pipeline.call("teleoperate", {})


# --- stopping the server during a stage ---


def test_sigterm_ends_the_server_the_way_ctrl_c_does(ui):
    with pytest.raises(KeyboardInterrupt):
        ui.stop_on_sigterm(15, None)
    source = (ROOT / "scripts/ui.py").read_text()
    assert "signal.signal(signal.SIGTERM, stop_on_sigterm)" in source


def stop_at_once(pipeline, monkeypatch):
    """The first turn of the main loop ends it as Ctrl-C (or SIGTERM, see stop_on_sigterm) would."""
    def interrupted():
        raise KeyboardInterrupt

    monkeypatch.setattr(pipeline.pipeline, "publish_status", interrupted)


def test_a_server_that_stops_interrupts_the_stage_and_waits_for_it(pipeline, monkeypatch):
    pipeline.run_fake("train", child=["sh", "-c", "trap 'sleep 2.5; exit 0' INT; printf 'trap %s\\n' set; while :; do sleep 0.05; done"])
    assert pipeline.wait_for_log("trap set")
    stop_at_once(pipeline, monkeypatch)
    pipeline.loop()
    assert pipeline.stage is None and pipeline.wait_for_log("train ended")


def test_a_server_that_stops_during_a_recording_lets_it_finish(pipeline, monkeypatch, datasets):
    pipeline.run_fake("record", values={"name": "cube"},
                      child=["sh", "-c", "stty raw -echo; printf 'ready\\n'; c=$(dd bs=1 count=1 2>/dev/null); printf 'key %s\\n' $c"])
    assert pipeline.wait_for_log("ready")
    stop_at_once(pipeline, monkeypatch)
    pipeline.loop()
    assert pipeline.stage is None and pipeline.wait_for_log("key q")


def test_the_wait_for_the_stage_is_bounded(pipeline, ui, monkeypatch):
    monkeypatch.setattr(ui, "SHUTDOWN_WAIT", 0.5)
    pipeline.run_fake("train", child=["sh", "-c", "trap '' INT; printf 'trap %s\\n' set; while :; do sleep 0.05; done"])
    assert pipeline.wait_for_log("trap set")
    stop_at_once(pipeline, monkeypatch)
    started = time.monotonic()
    pipeline.loop()
    assert time.monotonic() - started < 3 and pipeline.stage == "train"


def test_a_server_that_stops_waits_for_the_end_steps_of_a_stage_whose_process_has_ended(pipeline, monkeypatch):
    """The stage's process is gone (nothing to signal) while its end steps run: the server still waits for them."""
    ended = []

    def slow_end(*args):
        time.sleep(1.5)  # e.g. the torque read, a calibration backup or a stamp upload
        ended.append(True)

    monkeypatch.setattr(pipeline.pipeline, "check_hold", slow_end)
    pipeline.run_fake("teleoperate", child=["true"])
    assert wait_until(lambda: pipeline.pid is None, 5) and pipeline.stage == "teleoperate"
    stop_at_once(pipeline, monkeypatch)
    pipeline.loop()
    assert ended == [True] and pipeline.stage is None


def test_a_server_that_stops_does_not_interrupt_a_recording_that_is_already_finishing(pipeline, monkeypatch, datasets):
    """After Stop's "q" LeRobot saves and uploads: a Ctrl-C then would cut that short."""
    pipeline.run_fake("record", values={"name": "cube"}, child=["sh", "-c",
                      "trap 'printf \"got %s\\n\" INT; exit 1' INT; stty raw -echo; printf 'ready\\n'; c=$(dd bs=1 count=1 2>/dev/null); "
                      "printf 'key %s\\n' $c; sleep 1; printf 'saved %s\\n' all"])
    assert pipeline.wait_for_log("ready")
    pipeline.call("stop", {})
    assert pipeline.wait_for_log("key q")
    stop_at_once(pipeline, monkeypatch)
    pipeline.loop()
    assert pipeline.stage is None and pipeline.wait_for_log("saved all")
    assert not any("got INT" in line for line in pipeline.lines)


def test_another_ctrl_c_while_the_server_waits_for_the_stage_is_ignored(pipeline, monkeypatch):
    """A second Ctrl-C or SIGTERM during the bounded wait neither ends the server with a traceback nor cuts the wait short."""
    pipeline.run_fake("train", child=["sh", "-c", "trap 'sleep 1.5; printf \"ended %s\\n\" gently; exit 0' INT; printf 'trap %s\\n' set; "
                                                  "while :; do sleep 0.05; done"])
    assert pipeline.wait_for_log("trap set")
    stop_at_once(pipeline, monkeypatch)

    def press_again():
        if pipeline.wait_for_log("The server is stopping"):
            time.sleep(0.3)
            os.kill(os.getpid(), signal.SIGINT)

    presser = threading.Thread(target=press_again)
    presser.start()
    try:
        pipeline.loop()
    except KeyboardInterrupt:
        pytest.fail("a second Ctrl-C ended the server in the middle of its wait")
    finally:
        presser.join()
    assert pipeline.stage is None and pipeline.wait_for_log("ended gently")
    assert pipeline.wait_for_log("still waiting for train")
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler  # what the wait changed is put back


def test_a_ctrl_c_right_after_the_server_starts_stopping_is_ignored_too(pipeline, monkeypatch):
    """The second Ctrl-C lands while the server logs that it is stopping, before it waits for the stage."""
    pipeline.run_fake("train", child=["sh", "-c", "trap 'exit 0' INT; printf 'trap %s\\n' set; while :; do sleep 0.05; done"])
    assert pipeline.wait_for_log("trap set")
    stop_at_once(pipeline, monkeypatch)
    say = pipeline.pipeline.say

    def say_and_press_again(text, *args, **kwargs):
        say(text, *args, **kwargs)
        if text.startswith("The server is stopping"):
            os.kill(os.getpid(), signal.SIGINT)

    monkeypatch.setattr(pipeline.pipeline, "say", say_and_press_again)
    try:
        pipeline.loop()
    except KeyboardInterrupt:
        pytest.fail("a Ctrl-C before the wait ended the server")
    assert pipeline.stage is None
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler


def test_a_running_stage_is_named_in_a_file_update_can_read(pipeline, ui, tmp_path):
    pipeline.run_fake("train", child=["sleep", "5"])
    assert (tmp_path / "elbo-ui.stage").read_text() == f"{os.getpid()} train\n"
    pipeline.call("stop", {})
    pipeline.wait_idle()
    assert not (tmp_path / "elbo-ui.stage").exists()


@pytest.mark.parametrize("runtime_dir", ["/run/user/1000", None])
def test_the_server_names_its_stage_in_the_workspace_whatever_the_session(ui, monkeypatch, runtime_dir):
    """`update` may run where XDG_RUNTIME_DIR is unset while the service has it, or the other way round."""
    if runtime_dir:
        monkeypatch.setenv("XDG_RUNTIME_DIR", runtime_dir)
    else:
        monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    assert ui.stage_file() == ROOT / ".elbo-ui.stage"


def _task(name):
    return tomllib.loads((ROOT / "pixi.toml").read_text())["feature"]["arm"]["tasks"][name]["cmd"]


def test_update_stops_the_server_pulls_installs_and_starts_it_again():
    cmd = _task("update")
    order = ["systemctl --user stop elbo-ui", "git pull --ff-only", "pixi install -e robot",
             "systemctl --user start elbo-ui"]
    positions = [cmd.index(part) for part in order]
    assert positions == sorted(positions)


def test_a_failed_update_starts_the_server_again_and_still_fails():
    cmd = _task("update")
    assert "set -e" not in cmd and "exit $status" in cmd  # the start must run after a failure, then the task must fail


def test_installing_the_service_twice_is_safe():
    cmd = _task("install-service")
    assert "mkdir -p" in cmd and "daemon-reload" in cmd and "enable --now elbo-ui" in cmd


# --- the host the server binds to ---


@pytest.fixture
def no_host(monkeypatch):
    monkeypatch.delenv("ELBO_UI_HOST", raising=False)


@pytest.fixture
def tailscale_host(monkeypatch):
    monkeypatch.setenv("ELBO_UI_HOST", "100.64.0.7")


def test_ui_binds_to_this_computer_when_no_host_is_set(no_host, pipeline):
    assert pipeline.server_options["host"] == "127.0.0.1"


def test_ui_passes_the_configured_host_to_the_server(tailscale_host, pipeline):
    assert pipeline.server_options["host"] == "100.64.0.7"


def test_a_malformed_follower_record_does_not_end_the_status(pipeline, tmp_path):
    (tmp_path / "elbo_tool/elbo.json").write_text('{"motors": ')
    assert pipeline.status_message()["calibration"] == {"id": "", "date": None}
    (tmp_path / "elbo_tool/elbo.json").write_text("{}")  # no motors
    assert pipeline.status_message()["calibration"] == {"id": "", "date": None}


# --- recalibrating from the laptop ---


def test_recalibrate_needs_the_confirmation_and_names_the_consequence(pipeline):
    with pytest.raises(RuntimeError, match="datasets and policies"):
        pipeline.call("calibrate-follower", {})
    with pytest.raises(RuntimeError, match="datasets and policies"):
        pipeline.call("calibrate-follower", {"confirm": "yes"})
    assert pipeline.requests.qsize() == 0 and not pipeline.pending
    pipeline.call("calibrate-follower", {"confirm": "RECALIBRATE"})
    assert pipeline.requests.qsize() == 1


def test_recalibrating_the_leader_needs_the_confirmation_too(pipeline):
    with pytest.raises(RuntimeError, match="Recalibrating the leader"):
        pipeline.call("calibrate-leader", {})
    assert pipeline.requests.qsize() == 0 and not pipeline.pending
    pipeline.call("calibrate-leader", {"confirm": "RECALIBRATE"})
    assert pipeline.requests.qsize() == 1


def test_aligning_the_leader_needs_no_confirmation(pipeline):
    pipeline.call("align-leader", {})
    assert pipeline.requests.qsize() == 1


def test_answer_reaches_the_running_stage(pipeline):
    pipeline.run_fake("calibrate-follower", child=["sh", "-c", "read line; echo got:$line"])
    pipeline.call("answer", {"text": "WRITE_EEPROM"})
    assert pipeline.wait_for_log("got:WRITE_EEPROM")


def test_a_prompt_without_a_newline_reaches_the_log_before_it_is_answered(pipeline):
    pipeline.run_fake("calibrate-follower", child=["sh", "-c", "printf 'Type X to continue: '; read line; echo got:$line"])
    assert pipeline.wait_for_log("Type X to continue:", timeout=1)
    pipeline.call("answer", {"text": "X"})
    assert pipeline.wait_for_log("got:X")


def test_answer_is_refused_when_idle(pipeline):
    with pytest.raises(RuntimeError, match="Nothing is running"):
        pipeline.call("answer", {"text": "y"})


def test_answer_is_refused_while_a_start_is_pending(pipeline):
    pipeline.call("calibrate-follower", {"confirm": "RECALIBRATE"})
    with pytest.raises(RuntimeError, match="Nothing is running"):
        pipeline.call("answer", {"text": "y"})


@pytest.fixture
def backups(ui, monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(ui, "backup", lambda *args: calls.append(args))
    (tmp_path / "calibration_repo/.git").mkdir(parents=True)
    monkeypatch.setenv("ELBO_SET", "set1")
    monkeypatch.setenv("ELBO_CALIBRATION_REPO", str(tmp_path / "calibration_repo"))
    return calls


def recalibrates(ui, stage, code=0):
    """A stage child that writes a new record for the arm the stage calibrates, then exits with `code`."""
    return ["sh", "-c", f"""printf '{{"motors": {{}}}}' > '{ui.ARMS[ui.CALIBRATES[stage]][1]}'; exit {code}"""]


@pytest.mark.parametrize("stage", ["calibrate-follower", "calibrate-leader"])
def test_successful_calibration_is_backed_up(pipeline, ui, backups, stage, tmp_path, monkeypatch):
    monkeypatch.setenv("ELBO_CALIBRATION_DIR", str(tmp_path / "cal"))
    pipeline.run_fake(stage, child=recalibrates(ui, stage))
    pipeline.wait_idle()
    assert backups == [(tmp_path / "calibration_repo", "set1", ROOT, tmp_path / "cal")]
    assert "backed up" in pipeline.last_line and "NOT" not in pipeline.last_line


def test_a_failed_backup_is_logged_and_the_server_goes_on(pipeline, ui, monkeypatch, backups):
    def broken(*args):
        raise RuntimeError("The backup is committed locally but not pushed to /x: no network")

    monkeypatch.setattr(ui, "backup", broken)
    pipeline.run_fake("calibrate-follower", child=recalibrates(ui, "calibrate-follower"))
    pipeline.wait_idle()
    assert "NOT backed up" in pipeline.last_line and "no network" in pipeline.last_line
    pipeline.call("teleoperate", {})  # the server takes the next start


def test_a_backup_that_exits_is_logged_and_the_server_goes_on(pipeline, ui, monkeypatch, backups):
    monkeypatch.setattr(ui, "backup", lambda *args: exit("Invalid set name 'a/b'"))
    pipeline.run_fake("calibrate-leader", child=recalibrates(ui, "calibrate-leader"))
    pipeline.wait_idle()
    assert "NOT backed up" in pipeline.last_line and "Invalid set name" in pipeline.last_line


def test_without_a_set_name_the_calibration_is_saved_but_not_backed_up(pipeline, ui, backups, monkeypatch):
    monkeypatch.delenv("ELBO_SET")
    pipeline.run_fake("calibrate-follower", child=recalibrates(ui, "calibrate-follower"))
    pipeline.wait_idle()
    assert backups == [] and "NOT backed up" in pipeline.last_line and "ELBO_SET" in pipeline.last_line


@pytest.mark.parametrize("code", [0, 1, 2, 130])
def test_a_calibration_that_leaves_the_record_as_it_was_is_not_backed_up(pipeline, backups, code):
    pipeline.run_fake("calibrate-follower", child=["sh", "-c", f"exit {code}"])
    pipeline.wait_idle()
    assert backups == [] and not pipeline.wait_for_log("press Align leader", timeout=0)


def test_a_calibration_committed_whose_last_torque_off_failed_is_backed_up(pipeline, ui, backups):
    pipeline.run_fake("calibrate-follower", child=recalibrates(ui, "calibrate-follower", code=1))
    pipeline.wait_idle()
    assert len(backups) == 1 and "backed up" in pipeline.last_line and "NOT" not in pipeline.last_line
    assert pipeline.wait_for_log("ended with exit code 1", timeout=0) and pipeline.wait_for_log("press Align leader", timeout=0)


# what is true after a restore that may not have completed: the follower's record can be compared with its motors; the
# leader's cannot (align-leader moved its range), but Align leader writes its whole calibration again from that record
# the calibrator's line for a verified restore; its partial form names fewer joints and lacks the second sentence
RESTORED = ("they are only if it printed \"Previous calibration restored and verified on <joints>. The servos' values from before "
            "this run are saved in <file>.\"")
RESTORE_ADVICE = {"calibrate-follower": "systemctl --user stop elbo-ui) and run `pixi run -e robot check-arm follower`",
                  "calibrate-leader": "press Align leader: it writes the leader's calibration again from its record"}


@pytest.mark.parametrize("stage", ["calibrate-follower", "calibrate-leader"])
def test_a_restore_that_did_not_complete_is_named_in_the_log(pipeline, stage):
    pipeline.run_fake(stage, child=["sh", "-c", "exit 4"])
    pipeline.wait_idle()
    assert pipeline.wait_for_log(f"{stage} ended with exit code 4: the restore of the previous calibration did not complete; "
                                 "the calibrator's lines above name the joints", timeout=0)
    assert pipeline.wait_for_log(RESTORE_ADVICE[stage], timeout=0)


@pytest.mark.parametrize("stage", ["calibrate-follower", "calibrate-leader"])
def test_a_calibration_ended_by_a_signal_may_not_have_restored(pipeline, stage):
    """Stop's SIGTERM or SIGKILL can cut the calibrator's restore short; pixi also reports the calibrator's exit 130 as SIGINT."""
    pipeline.run_fake(stage, child=["sh", "-c", "kill -TERM $$"])
    pipeline.wait_idle()
    assert pipeline.wait_for_log(f"{stage} ended with exit code -15: the restore of the previous calibration may not have completed "
                                 f"({RESTORED}). Before anything else, ", timeout=0)
    assert pipeline.wait_for_log(RESTORE_ADVICE[stage], timeout=0)


def test_the_check_it_advises_runs_in_the_servers_own_environment(pipeline, monkeypatch):
    """On the Pi there is no `default` environment: the command must work as typed where the server runs."""
    monkeypatch.setenv("PIXI_ENVIRONMENT_NAME", "default")
    pipeline.run_fake("calibrate-follower", child=["sh", "-c", "exit 4"])
    pipeline.wait_idle()
    assert pipeline.wait_for_log("run `pixi run -e default check-arm follower`", timeout=0)


def test_a_leader_recalibration_that_committed_and_then_ended_early_says_to_align(pipeline, ui, backups, monkeypatch):
    """calibrate-leader is the calibrator, then the alignment: the second may not have run or finished."""
    levels = levels_of(pipeline, monkeypatch)
    child = recalibrates(ui, "calibrate-leader")
    pipeline.run_fake("calibrate-leader", child=[*child[:2], child[2].replace("exit 0", "kill -TERM $$")])
    pipeline.wait_idle()
    line = "The leader may not be aligned to the follower: press Align leader before you teleoperate."
    assert levels.get(line) == ui.LogLevel.Warning and len(backups) == 1


def test_a_first_calibration_that_saved_nothing_says_so_and_names_the_servo_values_it_kept(pipeline, ui, backups):
    record = ui.ARMS["follower"][1]
    record.unlink()  # a new arm: no record before the stage
    before = record.parent / f"{record.stem}.20261221T100000Z.servo-before.json"
    (record.parent / f"{record.stem}.20991231T000000Z.servo-before.json").write_text("{}")  # an earlier run's file is not named
    pipeline.run_fake("calibrate-follower", child=["sh", "-c", f"echo '{{}}' > '{before}'; kill -TERM $$"])
    pipeline.wait_idle()
    assert pipeline.wait_for_log(f"No follower calibration was saved: calibrate the follower again before you use it. "
                                 f"{before} holds the servos' values from before the run.", timeout=0)
    assert backups == [] and not any("restore" in line or "check-arm" in line for line in pipeline.lines)


def levels_of(pipeline, monkeypatch):
    """The level of every line the pipeline logs from here on, by its text."""
    levels, say = {}, pipeline.pipeline.say
    monkeypatch.setattr(pipeline.pipeline, "say", lambda text, level=None, **kw: (levels.update({text: level}), say(text, level, **kw)
                                                                                    if level is not None else say(text))[1])
    return levels


@pytest.mark.parametrize("stage", ["calibrate-follower", "calibrate-leader"])
def test_a_calibration_stopped_with_ctrl_c_is_a_warning_that_points_to_the_calibrators_lines(pipeline, ui, monkeypatch, stage):
    """pixi reports the calibrator's 130 (restore verified, or nothing written) as SIGINT; an unverified restore exits 4."""
    levels = levels_of(pipeline, monkeypatch)
    pipeline.run_fake(stage, child=["sh", "-c", "kill -INT $$"])
    pipeline.wait_idle()
    line = next(text for text in levels if text.startswith(f"{stage} ended"))
    assert line.startswith(f"{stage} ended with exit code -2: the calibration was stopped. The calibrator's lines above say whether "
                           f"the previous values are back ({RESTORED}). If they are not, ")
    assert RESTORE_ADVICE[stage] in line and "Before anything else" not in line and levels[line] == ui.LogLevel.Warning


@pytest.mark.parametrize("ending", ["kill -TERM $$", "kill -INT $$", "exit 4"])
@pytest.mark.parametrize("stage", ["calibrate-follower", "calibrate-leader"])
def test_a_calibration_that_lost_its_record_gives_no_restore_advice(pipeline, ui, backups, stage, ending):
    """The record goes only after the commit: the motors hold the new values, so no restore happened and no check applies."""
    record = ui.ARMS[ui.CALIBRATES[stage]][1]
    pipeline.run_fake(stage, child=["sh", "-c", f"rm '{record}'; {ending}"])
    pipeline.wait_idle()
    assert backups == [] and pipeline.wait_for_log(f"calibrate the {ui.CALIBRATES[stage]} again", timeout=0)
    assert not any("restore" in line or "check-arm" in line or "Align leader" in line for line in pipeline.lines)


def test_a_calibration_that_committed_and_then_ended_by_a_signal_is_backed_up_without_restore_advice(pipeline, ui, backups):
    child = recalibrates(ui, "calibrate-follower")
    pipeline.run_fake("calibrate-follower", child=[*child[:2], child[2].replace("exit 0", "kill -TERM $$")])
    pipeline.wait_idle()
    assert len(backups) == 1 and pipeline.wait_for_log("press Align leader", timeout=0)
    assert not any("restore" in line or "check-arm" in line for line in pipeline.lines)


def test_an_alignment_ended_by_a_signal_says_to_align_again_before_teleoperating(pipeline):
    pipeline.run_fake("align-leader", child=["sh", "-c", "kill -TERM $$"])
    pipeline.wait_idle()
    assert pipeline.wait_for_log("align-leader ended with exit code -15: the leader may be half written. "
                                 "Press Align leader again before you teleoperate.", timeout=0)


def test_a_stage_whose_child_never_starts_its_program_is_killed_and_reported(pipeline, ui, monkeypatch):
    """The wait for the exec runs on the main loop: it must end, and leave no child or descriptor behind."""
    monkeypatch.setattr(ui, "EXEC_WAIT", 0.3)
    monkeypatch.setattr(ui, "command", lambda stage, values: ["true"])
    monkeypatch.setattr(ui.os, "execvp", lambda *args: time.sleep(60))  # the forked child hangs before its exec
    before = len(os.listdir("/proc/self/fd"))
    with pytest.raises(RuntimeError, match="had not started its program after 0.3 s, so it was killed"):
        pipeline.pipeline.run("train", {})
    assert pipeline.pid is None and pipeline.terminal is None and pipeline.stage is None
    assert len(os.listdir("/proc/self/fd")) == before


@pytest.mark.parametrize("stage", ["calibrate-follower", "calibrate-leader"])
def test_a_record_missing_after_a_calibration_is_named_with_the_old_one(pipeline, ui, backups, stage):
    """Killed between moving the old record aside and writing the new one: nothing to back up, nothing to align to."""
    record = ui.ARMS[ui.CALIBRATES[stage]][1]
    pipeline.run_fake(stage, child=["sh", "-c", f"rm '{record}'; exit 1"])
    pipeline.wait_idle()
    assert backups == []
    assert pipeline.wait_for_log(f"{record} is missing or cannot be read: the calibrator was stopped while it replaced it. "
                                 f"The old one is {record.stem}.<time>.previous.json in {record.parent}. The motors may hold the "
                                 f"values just written, which no record describes: calibrate the {ui.CALIBRATES[stage]} again.", timeout=0)
    assert not any("Align leader" in line or "backed up" in line for line in pipeline.lines)


def test_exit_code_4_of_another_stage_is_not_a_restore(pipeline):
    pipeline.run_fake("align-leader", child=["sh", "-c", "exit 4"])
    pipeline.wait_idle()
    assert pipeline.wait_for_log("align-leader ended with exit code 4", timeout=0)
    assert not pipeline.wait_for_log("restore", timeout=0)


def test_aligning_the_leader_is_not_backed_up(pipeline, backups):
    pipeline.run_fake("align-leader", child=["true"])
    pipeline.wait_idle()
    assert backups == []


def test_the_layout_has_a_button_for_each_recalibrate_service():
    panels = json.loads((ROOT / "foxglove/elbo_twin.json").read_text())["configById"]
    services = {panel["serviceName"]: panel for name, panel in panels.items() if name.startswith("CallService!")}
    for name in ("calibrate-follower", "calibrate-leader", "align-leader", "answer"):
        assert f"/pipeline/{name}" in services
    for name in ("calibrate-follower", "calibrate-leader"):  # the person types the confirmation, so the consequence is read first
        assert json.loads(services[f"/pipeline/{name}"]["requestPayload"]) == {"confirm": ""}
    assert json.loads(services["/pipeline/answer"]["requestPayload"]) == {"text": ""}


# --- datasets on Hugging Face ---

@pytest.fixture
def datasets(pipeline, monkeypatch, tmp_path):
    """The working folder is tmp_path, whose datasets/ folder is where the stages look."""
    shutil.copy(ROOT / "pixi.toml", tmp_path)  # the start handler reads the tasks from it
    monkeypatch.chdir(tmp_path)
    return tmp_path / "datasets"


def make_dataset(root, name, stamp=None, episodes=2, codec="h264"):
    (root / name / "meta").mkdir(parents=True)
    features = {"observation.images.wrist": {"dtype": "video", "info": {"video.codec": codec}}} if codec else {}
    (root / name / "meta/info.json").write_text(json.dumps({"total_episodes": episodes, "features": features}))
    if stamp:
        (root / name / "meta/elbo_calibration.json").write_text(json.dumps({"follower": stamp}))


def follower_id(pipeline):
    from robot_state import calibration_identity
    return calibration_identity(pipeline.ui.ARMS["follower"][1])["id"]


@pytest.mark.parametrize("stage", ["record", "replay", "rollout", "train"])
def test_a_stage_that_names_the_account_is_refused_without_one(pipeline, monkeypatch, stage):
    monkeypatch.setenv("PIXI_ENVIRONMENT_NAME", "default")  # every stage is available
    monkeypatch.delenv("HF_USER")
    with pytest.raises(RuntimeError, match="Set HF_USER in local.env."):
        pipeline.call(stage, {"name": "cube"})
    assert pipeline.requests.qsize() == 0 and not pipeline.pending


def refused_with(pipeline, message):
    for name, request in (("answer", {"text": "y"}), ("stop", {}), ("next_episode", {}), ("teleoperate", {}), ("replay", {"name": "x", "episode": "0"})):
        with pytest.raises(RuntimeError, match=message):
            pipeline.call(name, request)


def test_a_download_does_not_hold_the_service_handler_and_shows_as_a_state(pipeline, ui, monkeypatch, datasets):
    inside, release = threading.Event(), threading.Event()

    def download(name, on_download=None):
        inside.set()
        assert release.wait(5)
        on_download()
        return True

    monkeypatch.setattr(ui, "ensure_local", download)
    pipeline.call("replay", {"name": "cube", "episode": "0"})  # returns while the download is going on
    try:
        assert inside.wait(5) and pipeline.wait_for_log("Looking for cube on Hugging Face...") and not any("Downloading" in line for line in pipeline.lines)
        refused_with(pipeline, r"Downloading cube from Hugging Face\. Wait until it is done\.")
        assert pipeline.status_message()["stage"] == "downloading cube" and pipeline.requests.qsize() == 0
    finally:
        release.set()
    assert wait_until(lambda: pipeline.requests.qsize() == 1, 5) and pipeline.wait_for_log("Downloading cube from Hugging Face...")
    assert pipeline.status_message()["stage"] == "idle"


def test_the_download_state_ends_when_the_download_fails(pipeline, ui, monkeypatch, datasets):
    def broken(name, on_download=None):
        raise OSError("no network")

    monkeypatch.setattr(ui, "ensure_local", broken)
    pipeline.call("replay", {"name": "cube", "episode": "0"})
    assert pipeline.wait_for_log("replay did not start") and wait_until(lambda: pipeline.status_message()["stage"] == "idle", 5)
    pipeline.call("teleoperate", {})


def test_a_dataset_that_is_here_is_not_downloaded_again(pipeline, ui, monkeypatch, datasets):
    make_dataset(datasets, "cube")
    monkeypatch.setattr(ui, "ensure_local", lambda name, on_download=None: True)
    pipeline.call("replay", {"name": "cube", "episode": "0"})
    assert wait_until(lambda: pipeline.requests.qsize() == 1, 5) and not any("Downloading" in line for line in pipeline.lines)


def test_replay_of_a_dataset_that_exists_nowhere_ends_with_a_line_and_frees_the_server(pipeline, ui, monkeypatch, datasets):
    monkeypatch.setattr(ui, "ensure_local", lambda name, on_download=None: False)
    pipeline.call("replay", {"name": "nope", "episode": "0"})
    assert pipeline.wait_for_log("There is no dataset nope") and wait_until(lambda: not pipeline.pending, 5)
    assert pipeline.requests.qsize() == 0
    pipeline.call("teleoperate", {})


def test_a_failed_download_ends_with_a_line_and_frees_the_server(pipeline, ui, monkeypatch, datasets):
    def broken(name, on_download=None):
        raise OSError("no network")

    monkeypatch.setattr(ui, "ensure_local", broken)
    pipeline.call("record", {"name": "cube"})
    assert pipeline.wait_for_log("record did not start: no network") and wait_until(lambda: not pipeline.pending, 5)
    assert pipeline.requests.qsize() == 0


@pytest.mark.parametrize("found", [True, False])
def test_record_continues_a_dataset_that_exists_here_or_on_the_hub(pipeline, ui, monkeypatch, datasets, found):
    monkeypatch.setattr(ui, "ensure_local", lambda name, on_download=None: found)
    pipeline.call("record", {"name": "cube"})
    assert wait_until(lambda: pipeline.requests.qsize() == 1, 5)
    assert pipeline.requests.get()[1]["resume"] is found


@pytest.mark.parametrize("stage, request_fields", [("replay", {"episode": "0"}), ("record", {}), ("rollout", {"server": "laptop"})])
def test_another_calibration_warns_and_still_starts(pipeline, ui, monkeypatch, datasets, stage, request_fields):
    make_dataset(datasets, "cube", stamp="aaaaaaaa")
    monkeypatch.setattr(ui, "ensure_local", lambda name, on_download=None: True)
    pipeline.call(stage, {"name": "cube", **request_fields})
    assert pipeline.wait_for_log(f"cube was recorded with calibration aaaaaaaa; the follower now has {follower_id(pipeline)}. Motion may be offset.")
    assert wait_until(lambda: pipeline.requests.qsize() == 1, 5)


def test_the_same_calibration_or_no_stamp_gives_no_warning(pipeline, ui, monkeypatch, datasets):
    monkeypatch.setattr(ui, "ensure_local", lambda name, on_download=None: True)
    make_dataset(datasets, "same", stamp=follower_id(pipeline))
    make_dataset(datasets, "old")
    for name in ("same", "old"):
        pipeline.call("replay", {"name": name, "episode": "0"})
        assert wait_until(lambda: pipeline.requests.qsize() == 1, 5)
        pipeline.requests.get()
        pipeline.pipeline.pending = False
    assert not any("Motion may be offset" in line for line in pipeline.lines)


@pytest.fixture
def uploads(ui, monkeypatch):
    sent = []
    monkeypatch.setattr(ui, "upload_stamp", sent.append)
    return sent


def test_a_finished_recording_is_stamped_and_the_stamp_uploaded(pipeline, datasets, uploads):
    make_dataset(datasets, "cube")
    pipeline.run_fake("record", child=["true"], values={"name": "cube"})
    pipeline.wait_idle()
    assert json.loads((datasets / "cube/meta/elbo_calibration.json").read_text()) == {"follower": follower_id(pipeline)}
    assert uploads == ["cube"]


def test_a_dataset_keeps_its_first_stamp_and_uploads_it_again(pipeline, datasets, uploads):
    """A first recording whose push failed stamped only here; the next one that ends well puts the stamp on the Hub."""
    make_dataset(datasets, "cube", stamp="aaaaaaaa")
    pipeline.run_fake("record", child=["true"], values={"name": "cube"})
    pipeline.wait_idle()
    assert json.loads((datasets / "cube/meta/elbo_calibration.json").read_text()) == {"follower": "aaaaaaaa"} and uploads == ["cube"]


def test_a_failed_stamp_upload_is_a_warning_and_the_server_goes_on(pipeline, ui, monkeypatch, datasets):
    def broken(name):
        raise OSError("no network")

    monkeypatch.setattr(ui, "upload_stamp", broken)
    make_dataset(datasets, "cube")
    pipeline.run_fake("record", child=["true"], values={"name": "cube"})
    pipeline.wait_idle()
    assert (datasets / "cube/meta/elbo_calibration.json").is_file() and "not on Hugging Face: no network" in pipeline.last_line
    pipeline.call("teleoperate", {})


def test_a_recording_that_saved_nothing_is_not_stamped(pipeline, datasets, uploads):
    pipeline.run_fake("record", child=["true"], values={"name": "empty"})  # stopped before the first episode was saved
    pipeline.wait_idle()
    assert not (datasets / "empty").exists() and uploads == []


def test_status_reports_episodes_and_the_cached_push_state_without_asking_the_hub(pipeline, ui, monkeypatch, datasets):
    make_dataset(datasets, "cube", episodes=4)
    monkeypatch.setattr(ui, "is_pushed", lambda name: pytest.fail("the status asked the Hub"))
    assert pipeline.status_message()["datasets"] == {"cube": {"episodes": 4, "pushed": False}}
    pipeline.pipeline.pushed = {"cube": True}
    assert pipeline.status_message()["datasets"] == {"cube": {"episodes": 4, "pushed": True}}


def test_the_push_state_is_refreshed_when_a_stage_ends(pipeline, ui, monkeypatch, datasets):
    make_dataset(datasets, "cube")
    monkeypatch.setattr(ui, "is_pushed", lambda name: name == "cube")
    pipeline.run_fake("teleoperate", child=["true"])
    pipeline.wait_idle()
    assert wait_until(lambda: pipeline.pushed == {"cube": True}, 5)


def test_without_a_calibration_repository_nothing_is_created_and_it_is_logged(pipeline, ui, monkeypatch, tmp_path):
    monkeypatch.setenv("ELBO_SET", "set1")
    monkeypatch.setenv("ELBO_CALIBRATION_REPO", str(tmp_path / "not_cloned"))
    pipeline.run_fake("calibrate-follower", child=recalibrates(ui, "calibrate-follower"))
    pipeline.wait_idle()
    assert "NOT backed up" in pipeline.last_line and "No calibration repository" in pipeline.last_line
    assert not (tmp_path / "not_cloned").exists()


def test_nothing_reaches_a_stage_during_its_backup(pipeline, ui, monkeypatch, backups):
    import threading

    inside, release = threading.Event(), threading.Event()
    monkeypatch.setattr(ui, "backup", lambda *args: (inside.set(), release.wait(10)))
    pipeline.run_fake("calibrate-follower", child=recalibrates(ui, "calibrate-follower"))
    try:
        assert inside.wait(5)
        for name, request in (("answer", {"text": "y"}), ("stop", {}), ("next_episode", {}), ("teleoperate", {})):
            with pytest.raises(RuntimeError, match="Backing up the new calibration"):
                pipeline.call(name, request)
        assert pipeline.status_message()["stage"] == "backing up the new calibration"
        assert pipeline.terminal is None and pipeline.pid is None and pipeline.requests.qsize() == 0
    finally:
        release.set()
    pipeline.wait_idle()
    assert pipeline.status_message()["stage"] == "idle"


def test_answer_and_stop_are_refused_once_a_stage_has_ended(pipeline):
    pipeline.run_fake("calibrate-leader", child=["true"])
    pipeline.wait_idle()
    for name in ("answer", "stop"):
        with pytest.raises(RuntimeError, match="Nothing is running"):
            pipeline.call(name, {"text": "y"})
    pipeline.pipeline.stage = "calibrate-leader"  # the window after the terminal closed and before the stage is cleared
    for name in ("answer", "stop"):
        with pytest.raises(RuntimeError, match="Nothing is running|has already ended"):
            pipeline.call(name, {"text": "y"})
    pipeline.pipeline.stage = None


@pytest.mark.parametrize("stage", ["teleoperate", "record", "train", "align-leader"])
def test_answer_goes_only_to_a_calibration(pipeline, datasets, stage):
    pipeline.run_fake(stage, child=["sleep", "5"], values={"name": "cube"})
    with pytest.raises(RuntimeError, match=f"only to a calibration.*{stage} is running"):
        pipeline.call("answer", {"text": "y"})


@pytest.mark.parametrize("request_fields, message", [({}, 'Send {"text": '), ({"txt": "y"}, 'Send {"text": '), ({"text": 5}, 'Send {"text": '),
                                                     ({"text": "x" * 101}, "at most 100"), ({"text": "a\nb"}, "printable"),
                                                     ({"text": "\x03"}, "printable"), ({"text": "\x1b[A"}, "printable")])
def test_an_answer_that_is_not_short_printable_text_is_refused(pipeline, request_fields, message):
    pipeline.run_fake("calibrate-follower", child=["sh", "-c", "read line; echo got:$line"])
    with pytest.raises(RuntimeError, match=re.escape(message)):
        pipeline.call("answer", request_fields)
    pipeline.call("answer", {"text": "x" * 100})
    assert pipeline.wait_for_log("got:" + "x" * 100)
    pipeline.wait_idle()


def test_an_answer_to_a_stage_that_is_not_reading_is_refused_and_never_blocks(pipeline):
    pipeline.run_fake("calibrate-follower", child=["sleep", "10"])  # never reads its terminal
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="not reading"):
        for _ in range(2000):  # the terminal's input buffer fills after a few hundred answers
            pipeline.call("answer", {"text": "x" * 100})
    assert time.monotonic() - started < 5
    assert pipeline.call("stop", {})["message"].startswith("Interrupted calibrate-follower")  # Stop is not held up by a stuck write
    pipeline.wait_idle()


def test_a_partly_sent_answer_names_the_stage_even_if_it_has_just_ended(pipeline, ui, monkeypatch):
    pipeline.run_fake("calibrate-follower", child=["sleep", "10"])

    def write_then_end(fd, data):
        pipeline.pipeline.stage = None  # the stage ends while its answer is being written
        return 1

    monkeypatch.setattr(ui.os, "write", write_then_end)
    try:
        with pytest.raises(RuntimeError) as refusal:
            pipeline.call("answer", {"text": "yes"})
    finally:
        monkeypatch.undo()
        pipeline.pipeline.stage = "calibrate-follower"  # so the fixture ends it
    assert str(refusal.value) == "calibrate-follower is not reading its input: only part of it was sent."


# --- Stop: Ctrl-C, then SIGTERM, then SIGKILL ---

# printf, so the logged command line does not contain the words a test waits for
TRAPS = "trap 'printf \"got %s\\n\" INT' INT; trap 'printf \"got %s\\n\" TERM' TERM; printf 'trap %s\\n' set; while :; do sleep 0.05; done"


@pytest.fixture
def quick_escalation(ui, monkeypatch):
    monkeypatch.setattr(ui, "ESCALATE_AFTER", 0.3)


@pytest.mark.parametrize("stage", ["calibrate-follower", "calibrate-leader"])
def test_stop_gives_a_calibration_time_to_restore_before_it_ends_it_harder(pipeline, ui, quick_escalation, monkeypatch, stage):
    monkeypatch.setattr(ui, "RESTORE_WAIT", 1.0)
    pipeline.run_fake(stage, child=["sh", "-c", TRAPS])
    assert pipeline.wait_for_log("trap set")
    assert pipeline.call("stop", {}) == {"message": f"Interrupted {stage}: the calibrator is putting the previous calibration back. "
                                                    "Wait for it to end: pressing Stop again after 1 seconds ends it harder and "
                                                    "can cut the restore short."}
    time.sleep(0.5)  # past ESCALATE_AFTER, within RESTORE_WAIT
    assert "wait 1 seconds" in pipeline.call("stop", {})["message"]
    time.sleep(0.6)
    assert not any("got TERM" in line for line in pipeline.lines)
    assert "SIGTERM" in pipeline.call("stop", {})["message"]
    assert pipeline.wait_for_log("got TERM")
    time.sleep(1.1)
    pipeline.call("stop", {})
    pipeline.wait_idle()


def test_stop_escalates_from_ctrl_c_to_sigterm_to_sigkill(pipeline, quick_escalation):
    pipeline.run_fake("train", child=["sh", "-c", TRAPS])
    assert pipeline.wait_for_log("trap set")
    assert pipeline.call("stop", {}) == {"message": "Interrupted train"}
    assert pipeline.wait_for_log("got INT")
    assert "just told to stop" in pipeline.call("stop", {})["message"]  # too soon: nothing more is sent
    time.sleep(0.4)
    assert not any("got TERM" in line for line in pipeline.lines)
    assert "SIGTERM" in pipeline.call("stop", {})["message"]
    assert pipeline.wait_for_log("got TERM")
    time.sleep(0.4)
    assert "Killed train" in pipeline.call("stop", {})["message"]
    pipeline.wait_idle()
    assert pipeline.wait_for_log("train ended with exit code -9")


def test_a_stage_counts_as_running_only_once_its_program_runs(pipeline, ui, monkeypatch):
    execvp = os.execvp

    def slow_exec(file, args):  # the forked copy of the server still has Python's Ctrl-C handler, which only sets a flag
        signal.signal(signal.SIGINT, lambda number, frame: None)
        time.sleep(0.3)
        execvp(file, args)

    monkeypatch.setattr(ui.os, "execvp", slow_exec)
    pipeline.run_fake("train", child=["sleep", "10"])
    assert pipeline.call("stop", {}) == {"message": "Interrupted train"}  # a Ctrl-C before the exec would be lost
    pipeline.wait_idle(timeout=3)


def test_stop_while_recording_finishes_then_escalates(pipeline, datasets, quick_escalation):
    pipeline.run_fake("record", child=["sh", "-c", TRAPS], values={"name": "cube"})
    assert pipeline.wait_for_log("trap set")
    assert pipeline.call("stop", {}) == {"message": "Finishing the recording. Press Stop again to interrupt it."}
    assert "just told to stop" in pipeline.call("stop", {})["message"]
    time.sleep(0.4)
    assert pipeline.call("stop", {}) == {"message": "Interrupted record"}
    assert pipeline.wait_for_log("got INT")
    time.sleep(0.4)
    assert "SIGTERM" in pipeline.call("stop", {})["message"]
    assert pipeline.wait_for_log("got TERM")
    time.sleep(0.4)
    assert "Killed record" in pipeline.call("stop", {})["message"]
    pipeline.wait_idle()


def test_a_rollout_killed_by_stop_reports_the_powered_follower(pipeline, powered, fake_bus, quick_escalation):
    pipeline.run_fake("rollout", child=["sh", "-c", "trap '' INT TERM; printf 'trap %s\\n' set; while :; do sleep 0.05; done"])
    assert pipeline.wait_for_log("trap set")
    assert pipeline.call("stop", {}) == {"message": STOPPING}
    for _ in range(2):
        time.sleep(0.4)
        pipeline.call("stop", {})
    pipeline.wait_idle()
    assert pipeline.holding and pipeline.wait_for_log(STOPPED) and not set(fake_bus.calls) & WRITES


def test_the_escalation_starts_again_with_the_next_stage(pipeline, quick_escalation):
    pipeline.run_fake("train", child=["sh", "-c", "trap 'exit 0' INT; printf 'trap %s\\n' set; while :; do sleep 0.05; done"])
    assert pipeline.wait_for_log("trap set")
    pipeline.call("stop", {}); pipeline.wait_idle()
    pipeline.run_fake("train", child=["sh", "-c", "trap 'exit 0' INT; printf 'trap %s\\n' set; while :; do sleep 0.05; done"])
    assert wait_until(lambda: sum("trap set" in line for line in pipeline.lines) == 2, 5)
    assert pipeline.call("stop", {}) == {"message": "Interrupted train"}
    pipeline.wait_idle()


def test_a_dataset_recorded_with_another_codec_is_not_continued(pipeline, ui, monkeypatch, datasets):
    make_dataset(datasets, "old", codec="av1")
    monkeypatch.setattr(ui, "ensure_local", lambda name, on_download=None: True)
    pipeline.call("record", {"name": "old"})
    assert pipeline.wait_for_log("old was recorded with av1 video and cannot be continued. Use a new name.") and wait_until(lambda: not pipeline.pending, 5)
    assert pipeline.requests.qsize() == 0


@pytest.mark.parametrize("codec", ["h264", "libx264", None])
def test_h264_and_an_unknown_codec_are_continued(pipeline, ui, monkeypatch, datasets, codec):
    make_dataset(datasets, "cube", codec=codec)
    monkeypatch.setattr(ui, "ensure_local", lambda name, on_download=None: True)
    pipeline.call("record", {"name": "cube"})
    assert wait_until(lambda: pipeline.requests.qsize() == 1, 5)


def test_a_recording_that_ends_with_an_error_is_stamped_but_not_uploaded(pipeline, datasets, uploads):
    make_dataset(datasets, "cube")
    pipeline.run_fake("record", child=["false"], values={"name": "cube"})
    pipeline.wait_idle()
    assert json.loads((datasets / "cube/meta/elbo_calibration.json").read_text()) == {"follower": follower_id(pipeline)} and uploads == []


def test_the_stamp_upload_shows_as_a_state_and_ends(pipeline, ui, monkeypatch, datasets):
    make_dataset(datasets, "cube")
    inside, release = threading.Event(), threading.Event()
    monkeypatch.setattr(ui, "upload_stamp", lambda name: (inside.set(), release.wait(10)))
    pipeline.run_fake("record", child=["true"], values={"name": "cube"})
    try:
        assert inside.wait(5)
        refused_with(pipeline, r"Finishing cube\. Wait until it is done\.")
        assert pipeline.status_message()["stage"] == "finishing cube"
    finally:
        release.set()
    pipeline.wait_idle()
    assert pipeline.status_message()["stage"] == "idle"


def test_a_stamp_upload_that_hangs_is_given_up(pipeline, ui, monkeypatch, datasets):
    make_dataset(datasets, "cube")
    release = threading.Event()
    monkeypatch.setattr(ui, "UPLOAD_TIMEOUT", 0.3)
    monkeypatch.setattr(ui, "upload_stamp", lambda name: release.wait(10))
    pipeline.run_fake("record", child=["true"], values={"name": "cube"})
    try:
        pipeline.wait_idle()
        assert pipeline.wait_for_log("not on Hugging Face") and pipeline.status_message()["stage"] == "idle"
    finally:
        release.set()


def test_a_download_in_staging_is_not_listed_as_a_dataset(pipeline, ui, monkeypatch, datasets):
    make_dataset(datasets / ".partial", "half")
    make_dataset(datasets, "cube")
    monkeypatch.setattr(ui, "is_pushed", lambda name: True)
    pipeline.pipeline.refresh_pushed()
    pipeline.refresher.join()
    assert list(pipeline.status_message()["datasets"]) == ["cube"] and list(pipeline.pushed) == ["cube"]


# --- rollout with the policy on a laptop, and the follower held when it goes away ---

HOLDING = "The rollout ended on its own. The follower is holding its position. Support it, then press Release."
FINISHED = "The rollout finished. The follower is holding its position. Support it, then press Release."
STOPPED = "Rollout stopped. The follower is holding its position. Support it, then press Release."
MOTORS_ON = "The follower's motors are on. It is holding its position. Support it, then press Release."
HOLD_STOP = "The follower is holding its position. Support it, then press Release."
STOPPING = "Stopping. The follower will hold its position. Support it, then press Release."
NOT_HOLDING = "The follower is not holding."
WRITES = {"disable_torque", "enable_torque", "write", "sync_write"}


@pytest.fixture
def powered(pipeline, fake_bus):
    """The follower's torque reads on from now (the server started beside a slack one)."""
    fake_bus.torque = 1


@pytest.fixture
def powered_at_start(fake_bus):
    fake_bus.torque = 1


@pytest.fixture
def unreadable_at_start(fake_bus):
    fake_bus.failures["sync_read"] = ConnectionError("Failed to sync read 'Torque_Enable'")


def test_rollout_that_dies_leaves_the_arm_held(pipeline, powered, fake_bus):
    pipeline.run_fake("rollout", child=["false"]); pipeline.wait_idle()
    assert pipeline.holding and "disable_torque" not in fake_bus.calls
    assert pipeline.status_message()["stage"] == "holding"
    assert pipeline.status_message()["holding"] is True and pipeline.wait_for_log(HOLDING)


def test_release_releases_a_held_arm(pipeline, powered, fake_bus):
    pipeline.run_fake("rollout", child=["false"]); pipeline.wait_idle()
    pipeline.call("release", {})
    assert not pipeline.holding and "disable_torque" in fake_bus.calls
    assert pipeline.status_message()["stage"] == "idle" and pipeline.status_message()["holding"] is False


def test_stop_while_holding_writes_nothing_and_says_to_press_release(pipeline, powered, fake_bus):
    pipeline.run_fake("rollout", child=["false"]); pipeline.wait_idle()
    fake_bus.calls.clear()
    for _ in range(3):  # a repeat press, or a second laptop's Stop, must not drop the arm
        assert pipeline.call("stop", {}) == {"message": HOLD_STOP}
    assert pipeline.holding and not fake_bus.calls


def test_release_is_refused_when_the_follower_is_not_holding(pipeline, fake_bus):
    with pytest.raises(RuntimeError, match=NOT_HOLDING):
        pipeline.call("release", {})
    pipeline.run_fake("train", child=["sleep", "5"])
    pipeline.pipeline.holding = True  # even a held follower is not released while a stage runs
    try:
        with pytest.raises(RuntimeError, match=NOT_HOLDING):
            pipeline.call("release", {})
    finally:
        pipeline.pipeline.holding = False
    assert not set(fake_bus.calls) & WRITES


def test_release_is_the_only_caller_of_release():
    source = (ROOT / "scripts/ui.py").read_text()
    assert source.count("self.release()") == 1


def test_nothing_starts_while_holding(pipeline, powered):
    pipeline.run_fake("rollout", child=["false"]); pipeline.wait_idle()
    with pytest.raises(RuntimeError, match="holding"):
        pipeline.call("teleoperate", {})


def test_a_rollout_that_finishes_holds_a_powered_follower(pipeline, powered, fake_bus):
    pipeline.run_fake("rollout", child=["true"]); pipeline.wait_idle()
    assert pipeline.holding and "disable_torque" not in fake_bus.calls and pipeline.wait_for_log(FINISHED)


@pytest.mark.parametrize("child", [["true"], ["false"]])
def test_a_rollout_that_ends_with_a_slack_follower_goes_idle(pipeline, fake_bus, child):
    """Finished with the torque off, or failed before the follower was switched on (no policy server, a failed dependency task)."""
    pipeline.run_fake("rollout", child=child); pipeline.wait_idle()
    assert not pipeline.holding and pipeline.status_message()["stage"] == "idle"
    assert not set(fake_bus.calls) & WRITES and fake_bus.call_args[-2][1] == ("Torque_Enable",)  # it looked, and wrote nothing
    pipeline.call("teleoperate", {})


def test_a_rollout_whose_follower_cannot_be_read_afterwards_holds(pipeline, fake_bus):
    fake_bus.failures["sync_read"] = ConnectionError("Failed to sync read 'Torque_Enable'")
    pipeline.run_fake("rollout", child=["true"]); pipeline.wait_idle()
    assert pipeline.holding and pipeline.status_message()["stage"] == "holding"


def test_a_rollout_killed_by_a_signal_holds(pipeline, powered, fake_bus):
    pipeline.run_fake("rollout", child=["sh", "-c", "kill -9 $$"]); pipeline.wait_idle()
    assert pipeline.holding and "disable_torque" not in fake_bus.calls and pipeline.wait_for_log(HOLDING)


@pytest.mark.parametrize("stage", ["rollout", "replay"])
def test_stop_during_a_rollout_or_replay_holds_and_only_release_lets_go(pipeline, powered, fake_bus, stage):
    pipeline.run_fake(stage, child=["sh", "-c", "trap 'exit 0' INT; printf 'trap %s\\n' set; while :; do sleep 0.05; done"])
    assert pipeline.wait_for_log("trap set")  # Ctrl-C once the trap is set (the logged command line does not contain these words)
    assert pipeline.call("stop", {}) == {"message": STOPPING}
    pipeline.wait_idle()
    assert pipeline.holding and "disable_torque" not in fake_bus.calls
    assert pipeline.wait_for_log(STOPPED if stage == "rollout" else MOTORS_ENDED.format(stage=stage))
    assert pipeline.call("stop", {}) == {"message": HOLD_STOP}
    assert pipeline.holding and "disable_torque" not in fake_bus.calls
    pipeline.call("release", {})
    assert not pipeline.holding and "disable_torque" in fake_bus.calls


def test_diffusion_is_refused_for_rollout(ui):
    with pytest.raises(ValueError, match="Diffusion cannot run"):
        ui.arguments("rollout", {"name": "x", "policy": "diffusion", "server": "laptop"})


def test_the_refusal_while_holding_says_what_to_do(pipeline, powered, monkeypatch):
    monkeypatch.setenv("PIXI_ENVIRONMENT_NAME", "default")  # every stage is available
    pipeline.run_fake("rollout", child=["false"]); pipeline.wait_idle()
    for stage, request in (("train", {"name": "x"}), ("rollout", {"name": "x", "server": "laptop"})):
        with pytest.raises(RuntimeError, match="holding.*Support it, then press Release"):
            pipeline.call(stage, request)
    assert pipeline.requests.qsize() == 0 and not pipeline.pending


MOTORS_ENDED = "{stage} ended and the follower's motors are still on. It is holding its position. Support it, then press Release."


@pytest.mark.parametrize("stage", ["teleoperate", "record", "replay", "calibrate-follower", "align-leader"])
@pytest.mark.parametrize("child", [["true"], ["false"], ["sh", "-c", "kill -9 $$"]])
def test_a_stage_that_leaves_the_follower_powered_holds(pipeline, powered, fake_bus, datasets, stage, child):
    """A stage that died before LeRobot switched the torque off (killed, the leader's cable lost, configure() failing midway)."""
    pipeline.run_fake(stage, child=child, values={"name": "cube"}); pipeline.wait_idle()
    assert pipeline.holding and pipeline.status_message()["stage"] == "holding"
    assert pipeline.wait_for_log(MOTORS_ENDED.format(stage=stage)) and not set(fake_bus.calls) & WRITES
    with pytest.raises(RuntimeError, match="press Release"):
        pipeline.call("teleoperate", {})


@pytest.mark.parametrize("stage", ["teleoperate", "record", "replay"])
def test_a_stage_that_leaves_the_follower_slack_goes_idle(pipeline, fake_bus, datasets, stage):
    pipeline.run_fake(stage, child=["false"], values={"name": "cube"}); pipeline.wait_idle()
    assert not pipeline.holding and pipeline.status_message()["stage"] == "idle"
    assert ("sync_read", ("Torque_Enable",)) in [(name, args) for name, args, _ in fake_bus.call_args] and not set(fake_bus.calls) & WRITES


def test_a_stage_whose_follower_cannot_be_read_afterwards_holds(pipeline, fake_bus):
    fake_bus.failures["sync_read"] = ConnectionError("Failed to sync read 'Torque_Enable'")
    pipeline.run_fake("teleoperate", child=["false"]); pipeline.wait_idle()
    assert pipeline.holding and pipeline.wait_for_log("teleoperate ended and the follower's torque could not be read")


def test_a_stage_without_the_arms_does_not_look_at_the_follower(pipeline, powered, fake_bus):
    pipeline.run_fake("train", child=["false"]); pipeline.wait_idle()
    assert not pipeline.holding and not fake_bus.calls


def test_the_idle_view_reads_the_torque_when_it_opens_the_follower(pipeline, fake_bus):
    pipeline.show_arms()
    assert not pipeline.holding and ("sync_read", ("Torque_Enable",)) in [(name, args) for name, args, _ in fake_bus.call_args]
    fake_bus.torque = 1  # e.g. a stage outside the server left it powered
    pipeline.show_arms()  # the bus is open already: not read again
    assert not pipeline.holding
    pipeline.close_arms()
    pipeline.show_arms()
    assert pipeline.holding and pipeline.last_line == MOTORS_ON and not set(fake_bus.calls) & WRITES


def test_a_follower_unreadable_at_start_is_read_when_the_idle_view_opens_it(unreadable_at_start, pipeline, fake_bus):
    assert not pipeline.holding
    with pytest.raises(ConnectionError):
        pipeline.show_arms()  # still unreadable: unknown, nothing changes
    assert not pipeline.holding
    del fake_bus.failures["sync_read"]
    fake_bus.torque = 1
    pipeline.close_arms()
    pipeline.show_arms()
    assert pipeline.holding and pipeline.last_line == MOTORS_ON and not set(fake_bus.calls) & WRITES


def test_a_follower_counted_as_holding_is_freed_when_the_idle_view_reads_it_slack(pipeline, fake_bus):
    fake_bus.failures["sync_read"] = ConnectionError("no answer")
    pipeline.run_fake("teleoperate", child=["false"]); pipeline.wait_idle()
    assert pipeline.holding
    del fake_bus.failures["sync_read"]
    pipeline.show_arms()
    assert not pipeline.holding and pipeline.wait_for_log("The follower's motors are off") and not set(fake_bus.calls) & WRITES


def test_a_start_queued_before_the_follower_was_found_powered_does_not_run(pipeline, powered, fake_bus, monkeypatch):
    pipeline.call("teleoperate", {})
    pipeline.pipeline.holding = True  # the idle view found the follower powered after the start was accepted
    monkeypatch.setattr(pipeline.pipeline, "publish_status", lambda: None)
    real = pipeline.requests
    monkeypatch.setattr(pipeline.pipeline, "requests", OneTurn(real))
    pipeline.loop()
    assert pipeline.stage is None and not pipeline.pending and pipeline.wait_for_log("teleoperate did not start")


class OneTurn:
    """The real request queue for one turn of the main loop; the next look ends the loop as Ctrl-C would."""

    def __init__(self, real):
        self.real, self.looks = real, 0

    def empty(self):
        self.looks += 1
        if self.looks > 1:
            raise KeyboardInterrupt
        return self.real.empty()

    def get(self):
        return self.real.get()


def test_a_release_that_fails_keeps_holding_and_release_can_be_pressed_again(pipeline, powered, fake_bus, monkeypatch):
    pipeline.run_fake("rollout", child=["false"]); pipeline.wait_idle()
    fake_bus.failures["disable_torque"] = ConnectionError("motor ID 3 did not answer")
    say = pipeline.pipeline.say  # another line is logged right after each one: the reply must carry the release's own error
    monkeypatch.setattr(pipeline.pipeline, "say", lambda text, *args, **kwargs: (say(text, *args, **kwargs), setattr(pipeline.pipeline, "last_line", "x")))
    with pytest.raises(RuntimeError, match="its motors did not answer.*no power.*motor ID 3 did not answer.*still counted as holding until it can be read"):
        pipeline.call("release", {})
    assert pipeline.holding and pipeline.status_message()["stage"] == "holding"
    assert pipeline.wait_for_log("motor ID 3 did not answer")
    del fake_bus.failures["disable_torque"]
    pipeline.call("release", {})
    assert not pipeline.holding


def test_a_release_whose_bus_cannot_be_opened_says_so(pipeline, powered, fake_bus):
    pipeline.run_fake("rollout", child=["false"]); pipeline.wait_idle()
    fake_bus.failures["connect"] = OSError("could not open port /dev/null")
    with pytest.raises(RuntimeError, match="its bus could not be opened.*still counted as holding until it can be read"):
        pipeline.call("release", {})
    assert pipeline.holding


def test_release_takes_the_port_from_the_idle_view_and_writes_only_the_torque(pipeline, powered, fake_bus):
    pipeline.run_fake("rollout", child=["false"]); pipeline.wait_idle()
    fake_bus.calls.clear(); fake_bus.call_args.clear()
    pipeline.show_arms()  # the idle view reads both arms while the follower holds: nothing is written
    assert not set(fake_bus.calls) & WRITES and pipeline.buses
    pipeline.call("release", {})
    assert pipeline.buses == {}  # the idle view let go of the port first; it opens it again on its next frame
    assert set(fake_bus.calls) & WRITES == {"disable_torque"}
    assert [kwargs for name, _, kwargs in fake_bus.call_args if name == "disconnect"] == [{"disable_torque": False}] * 3


def test_a_server_that_starts_beside_a_powered_follower_holds(powered_at_start, pipeline):
    assert pipeline.holding and pipeline.status_message()["stage"] == "holding" and pipeline.last_line == MOTORS_ON
    assert [name for name, _, _ in pipeline.startup_calls] == ["connect", "sync_read", "disconnect"]  # one read, nothing written
    assert pipeline.startup_calls[1][1] == ("Torque_Enable",) and pipeline.startup_calls[2][2] == {"disable_torque": False}
    with pytest.raises(RuntimeError, match="holding"):
        pipeline.call("teleoperate", {})


def test_a_server_that_starts_beside_a_slack_follower_does_not_hold(pipeline):
    assert not pipeline.holding and pipeline.status_message()["stage"] == "idle"


def test_a_follower_that_cannot_be_read_at_start_is_not_held(unreadable_at_start, pipeline):
    assert not pipeline.holding


def test_the_status_goes_out_while_holding(pipeline, powered, monkeypatch):
    pipeline.run_fake("rollout", child=["false"]); pipeline.wait_idle()
    sent = []
    monkeypatch.setattr(pipeline.pipeline, "publish_status", lambda: sent.append(pipeline.status_message()))
    monkeypatch.setattr(pipeline.pipeline, "requests", FirstEmptyThenStop())
    pipeline.loop()
    assert sent and sent[-1]["stage"] == "holding"


class FirstEmptyThenStop:
    """A request queue for one turn of the main loop: the second look at it ends the loop as Ctrl-C would."""

    def __init__(self):
        self.looks = 0

    def empty(self):
        self.looks += 1
        if self.looks > 1:
            raise KeyboardInterrupt
        return True


@pytest.mark.parametrize("field, value", [("server", "my laptop"), ("server", "-oProxyCommand=x"), ("server", "a'b"), ("server", "a/b"),
                                          ("server", ""), ("name", "a b"), ("name", "-x")])
def test_a_rollout_with_a_bad_name_or_server_is_refused_before_it_is_queued(pipeline, field, value):
    with pytest.raises(ValueError, match=field):
        pipeline.call("rollout", {"name": "cube", "server": "laptop", field: value})
    assert pipeline.requests.qsize() == 0 and not pipeline.pending


@pytest.mark.parametrize("server", ["100.64.0.9", "my-laptop", "my-laptop.tail1234.ts.net"])
def test_a_tailscale_address_or_name_is_a_good_server(ui, server):
    assert ui.arguments("rollout", {"name": "cube", "server": server})["server"] == server


def test_the_hub_stamp_lookup_shows_as_a_state(pipeline, ui, monkeypatch, datasets):
    inside, release = threading.Event(), threading.Event()
    monkeypatch.setattr(ui, "hub_calibration", lambda name: (inside.set(), release.wait(10), None)[2])
    pipeline.call("rollout", {"name": "cube", "server": "laptop"})
    try:
        assert inside.wait(5)
        refused_with(pipeline, r"Looking up cube on Hugging Face\. Wait until it is done\.")
        assert pipeline.status_message()["stage"] == "looking up cube"
    finally:
        release.set()
    assert wait_until(lambda: pipeline.requests.qsize() == 1, 5) and pipeline.status_message()["stage"] == "idle"


def children() -> set[int]:
    """The live child processes of this test process."""
    found = set()
    for path in Path(f"/proc/{os.getpid()}/task").glob("*/children"):
        found |= {int(pid) for pid in path.read_text().split()}
    return found


def test_a_stage_whose_program_does_not_exist_ends_and_leaves_nothing_running(pipeline):
    before = children()
    pipeline.run_fake("train", child=["elbo-no-such-program"])
    pipeline.wait_idle()
    assert pipeline.wait_for_log("elbo-no-such-program did not start") and pipeline.wait_for_log("train ended with exit code 127")
    assert children() <= before


def test_rollout_asks_the_laptop_and_holds_on_disconnect():
    cmd = _task("rollout")
    for flag in ("--inference.type=remote", "--inference.endpoint=tcp/{{ server }}:7447", "--inference.deployment={{ policy }}_{{ name }}",
                 "--inference.semantics=elbo-follower-degrees-v1", "--inference.encoding=jpeg",
                 "--robot.disable_torque_on_disconnect=false", "--robot.max_relative_target=5", "--return_to_initial_position=false"):
        assert flag in cmd
    assert "--policy." not in cmd and "checkpoint" not in cmd
    assert (ROOT / "pixi.toml").read_text().count("max_relative_target=5") == 1


def test_the_laptop_task_fills_the_template_and_serves_it():
    manifest = tomllib.loads((ROOT / "pixi.toml").read_text())
    task = manifest["feature"]["gpu"]["tasks"]["serve-policy"]
    assert [(item["arg"], item.get("default")) for item in task["args"]] == [("name", None), ("policy", "act"), ("checkpoint", "last")]
    assert task["cmd"] == "python scripts/serve_policy.py {{ name }} {{ policy }} {{ checkpoint }}"
    assert "elbo-follower-degrees-v1" in (ROOT / "deploy/policy_server.yaml").read_text()


def test_rollout_without_a_local_copy_reads_the_stamp_from_the_hub(pipeline, ui, monkeypatch, datasets):
    asked = []
    monkeypatch.setattr(ui, "hub_calibration", lambda name: asked.append(name) or "aaaaaaaa")  # the local copy was freed
    pipeline.call("rollout", {"name": "cube", "server": "laptop"})
    assert pipeline.wait_for_log(f"cube was recorded with calibration aaaaaaaa; the follower now has {follower_id(pipeline)}. Motion may be offset.")
    assert wait_until(lambda: pipeline.requests.qsize() == 1, 5) and asked == ["cube"]


def test_a_local_copy_is_not_looked_up_on_the_hub(pipeline, ui, monkeypatch, datasets):
    make_dataset(datasets, "cube", stamp=follower_id(pipeline))
    monkeypatch.setattr(ui, "hub_calibration", lambda name: pytest.fail("asked the Hub"))
    pipeline.call("rollout", {"name": "cube", "server": "laptop"})
    assert wait_until(lambda: pipeline.requests.qsize() == 1, 5) and not any("Motion may be offset" in line for line in pipeline.lines)


@pytest.mark.parametrize("policy", ["act", "smolvla"])
def test_the_rollout_command_is_one_the_installed_lerobot_accepts(policy, monkeypatch):
    """The task rendered as pixi renders it, then read as `lerobot-rollout` reads it: no robot, no network."""
    pytest.importorskip("lerobot_robot_elbo")  # the arm plugin is not in the desk environment
    import draccus
    import jinja2
    import lerobot.scripts.lerobot_rollout  # noqa: F401  registers the camera and robot types as the command does
    from lerobot.rollout.configs import RolloutConfig

    values = {"name": "pi_first", "server": "100.64.0.9", "policy": policy, "task": "Pick up the cube", "duration": "60", "display": "false"}
    line = jinja2.Template(_task("rollout")).render(values).replace("\\\n", " ")
    line = line.replace("$ELBO_FOLLOWER_PORT", "/dev/null").replace(
        "$ELBO_CAMERAS", "{wrist: {type: opencv, index_or_path: /dev/null, width: 640, height: 480, fps: 30, fourcc: MJPG}}")
    program, *args = shlex.split(line)
    monkeypatch.setattr(sys, "argv", [program, *args])  # LeRobot looks at the command line for --policy.path
    config = draccus.parse(RolloutConfig, args=args)
    assert program == "lerobot-rollout" and config.policy is None and config.device is None
    remote = config.inference
    assert (remote.type, remote.endpoint, remote.deployment) == ("remote", "tcp/100.64.0.9:7447", f"{policy}_pi_first")
    assert (remote.semantics, remote.encoding, remote.handshake_timeout_s, remote.action_starvation_grace_s) == ("elbo-follower-degrees-v1", "jpeg", 10.0, 1.0)
    assert config.robot.type == "elbo_follower" and config.robot.disable_torque_on_disconnect is False
    assert config.robot.max_relative_target == 5.0 and type(config.robot.max_relative_target) is float  # LeRobot clips only with a float
    assert config.return_to_initial_position is False
    assert config.rename_map == ({"observation.images.wrist": "observation.images.camera1"} if policy == "smolvla" else {})


# --- values typed into Foxglove reach a shell command: every field is checked before a stage is queued ---


@pytest.mark.parametrize("task", ["it's", 'say "hi"', "cost $5", "`id`", "one\ntwo", "a; b", "a|b", "a\\b", "a&b", "x" * 201])
def test_a_task_with_anything_but_plain_words_is_refused(ui, task):
    with pytest.raises(ValueError, match="task.*letters, digits, spaces"):
        ui.arguments("record", {"name": "cube", "task": task})


def test_a_normal_task_sentence_passes(ui):
    sentence = "Pick up the cube, and place it in the bin. Step_1 - go"
    assert ui.arguments("record", {"name": "cube", "task": sentence})["task"] == sentence
    assert ui.arguments("rollout", {"name": "cube", "server": "laptop", "task": sentence})["task"] == sentence


@pytest.mark.parametrize("stage, field, value", [("rollout", "duration", "60; id"), ("rollout", "duration", "abc"), ("rollout", "duration", 0),
                                                 ("rollout", "duration", -5), ("rollout", "duration", True), ("rollout", "duration", 1e9),
                                                 ("record", "episodes", "3 && id"), ("record", "episodes", 2.5), ("replay", "episode", "$(id)"),
                                                 ("replay", "episode", -1), ("train", "steps", "10; id"), ("train", "steps", 0)])
def test_a_number_that_is_not_a_sane_number_is_refused(ui, stage, field, value):
    request = {"name": "cube", field: value}
    if stage == "rollout":
        request["server"] = "laptop"
    with pytest.raises(ValueError, match=field):
        ui.arguments(stage, request)


def test_numbers_are_rendered_back_as_numbers(ui):
    assert ui.arguments("rollout", {"name": "cube", "server": "laptop", "duration": "45"})["duration"] == 45
    assert ui.arguments("rollout", {"name": "cube", "server": "laptop", "duration": 7.5})["duration"] == 7.5
    assert ui.arguments("record", {"name": "cube", "episodes": 3.0})["episodes"] == 3
    assert ui.arguments("replay", {"name": "cube", "episode": "0"})["episode"] == 0
    assert ui.arguments("train", {"name": "cube", "steps": "1000"})["steps"] == 1000
    assert ui.arguments("train", {"name": "cube"})["steps"] == ""  # the default: the task picks the policy's own


@pytest.mark.parametrize("stage", ["record", "replay", "train"])
@pytest.mark.parametrize("name", ["a b", "-x", "a;b", "a'b", "$(id)", ""])
def test_every_stage_that_takes_a_dataset_name_checks_it(ui, stage, name):
    with pytest.raises(ValueError, match="name"):
        ui.arguments(stage, {"name": name})


@pytest.mark.parametrize("field, value", [("private", "true; id"), ("policy", "act; id")])
def test_the_other_fields_that_reach_a_command_are_checked(ui, field, value):
    stage = "record" if field == "private" else "train"
    with pytest.raises(ValueError, match=field):
        ui.arguments(stage, {"name": "cube", field: value})


def test_a_refused_task_is_not_queued(pipeline, monkeypatch):
    monkeypatch.setenv("HF_USER", "someone")
    with pytest.raises(ValueError, match="task"):
        pipeline.call("record", {"name": "cube", "task": "a; b"})
    assert pipeline.requests.qsize() == 0 and not pipeline.pending


def test_the_rollout_button_asks_for_a_server_and_says_where_it_comes_from():
    panels = json.loads((ROOT / "foxglove/elbo_twin.json").read_text())["configById"]
    panel = panels["CallService!rollout"]
    request = json.loads(panel["requestPayload"])
    assert request["server"] == ""  # without the field the request is refused
    assert "serve-policy" in panel["buttonTooltip"]


def _update_run(tmp_path, start_status, installed_unit=None, stage_pid=None, runtime_dir=True):
    """The `update` task's bash body, with systemctl, git and pixi replaced by stubs that log their calls.

    `installed_unit`: the text of the unit already installed (None: none). `stage_pid`: a server process named in the stage file,
    which the server keeps in the workspace (tmp_path here). `runtime_dir`: whether XDG_RUNTIME_DIR is set.
    """
    stubs = tmp_path / "bin"
    stubs.mkdir()
    (tmp_path / "deploy").mkdir()
    shutil.copy(ROOT / "deploy/elbo-ui.service", tmp_path / "deploy")
    if installed_unit is not None:
        (tmp_path / ".config/systemd/user").mkdir(parents=True)
        (tmp_path / ".config/systemd/user/elbo-ui.service").write_text(installed_unit)
    runtime = tmp_path / "run"
    runtime.mkdir()
    if stage_pid is not None:
        (tmp_path / ".elbo-ui.stage").write_text(f"{stage_pid} record\n")
    log = tmp_path / "calls"
    for program in ("systemctl", "git", "pixi"):
        code = start_status if program == "systemctl" else "0"
        body = f'echo "{program} $*" >> {log}\n'
        if program == "systemctl":
            body += f'[ "$2" = start ] && exit {start_status}\nexit 0\n'
        else:
            body += "exit 0\n"
        (stubs / program).write_text("#!/bin/sh\n" + body)
        (stubs / program).chmod(0o755)
    env = {"PATH": f"{stubs}:/usr/bin:/bin", "PIXI_PROJECT_ROOT": str(tmp_path), "HOME": str(tmp_path)}
    if runtime_dir:
        env["XDG_RUNTIME_DIR"] = str(runtime)
    import subprocess
    result = subprocess.run(["bash", "-c", _task("update")], env=env, capture_output=True, text=True)
    _update_run.stderr = result.stderr
    return result.returncode, log.read_text() if log.exists() else ""


def test_update_fails_when_the_final_start_fails(tmp_path):
    status, calls = _update_run(tmp_path, start_status=1)
    assert status != 0 and "systemctl --user start elbo-ui" in calls


def test_update_succeeds_when_everything_works(tmp_path):
    status, calls = _update_run(tmp_path, start_status=0)
    assert status == 0 and "pixi install -e robot" in calls


def test_update_installs_a_changed_unit_before_it_starts_the_server(tmp_path):
    status, calls = _update_run(tmp_path, start_status=0, installed_unit="[Service]\nExecStart=old\n")
    assert status == 0
    assert (tmp_path / ".config/systemd/user/elbo-ui.service").read_text() == (ROOT / "deploy/elbo-ui.service").read_text()
    lines = calls.splitlines()
    assert lines.index("systemctl --user daemon-reload") < lines.index("systemctl --user start elbo-ui")


def test_update_leaves_an_unchanged_unit_alone(tmp_path):
    status, calls = _update_run(tmp_path, start_status=0, installed_unit=(ROOT / "deploy/elbo-ui.service").read_text())
    assert status == 0 and "daemon-reload" not in calls


@pytest.mark.parametrize("runtime_dir", [True, False])
def test_update_refuses_while_a_stage_runs(tmp_path, runtime_dir):
    status, calls = _update_run(tmp_path, start_status=0, stage_pid=os.getpid(), runtime_dir=runtime_dir)  # a live process: this test
    assert status != 0 and calls == "" and "record is running" in _update_run.stderr
    assert f"delete {tmp_path / '.elbo-ui.stage'}" in _update_run.stderr  # the way out when the file is stale


def test_update_goes_on_when_the_stage_file_names_a_server_that_is_gone(tmp_path):
    status, calls = _update_run(tmp_path, start_status=0, stage_pid=2 ** 22 + 1)  # above the largest process id
    assert status == 0 and "systemctl --user stop elbo-ui" in calls


def test_private_is_passed_on_as_true_or_false(ui):
    assert ui.arguments("record", {"name": "cube", "private": "TRUE"})["private"] == "true"
    assert ui.arguments("record", {"name": "cube", "private": True})["private"] == "true"


def test_the_stop_button_says_what_stop_does_now():
    panels = json.loads((ROOT / "foxglove/elbo_twin.json").read_text())["configById"]
    tip = panels["CallService!stop"]["buttonTooltip"]
    assert "Ending Teleoperate or Record lets the follower go slack: support it first" in tip
    assert "After Rollout or Replay it holds until Release" in tip and "switch off" not in tip


def test_the_stop_button_gives_the_waits_stop_uses(ui):
    tip = json.loads((ROOT / "foxglove/elbo_twin.json").read_text())["configById"]["CallService!stop"]["buttonTooltip"]
    assert f"again after {ui.ESCALATE_AFTER:g} seconds" in tip and f"During a recalibration wait {ui.RESTORE_WAIT:g} seconds" in tip


@pytest.mark.parametrize("path", ["scripts/ui.py", "README.md", "pixi.toml", "foxglove/elbo_twin.json"])
def test_no_sentence_says_stop_never_lets_the_follower_go(path):
    """Ending Teleoperate or Record switches the follower's torque off: Stop then lets it go slack."""
    text = (ROOT / path).read_text()
    for phrase in ("never lets the follower go", "Stop never does", "Stop ends the running stage and never writes to a motor",
                   "Release is the only button that lets the follower go slack"):
        assert phrase not in text, phrase


def test_the_readme_says_stop_lets_the_follower_go_slack_after_teleoperate_and_record():
    text = (ROOT / "README.md").read_text()
    assert "Ending Teleoperate or Record with Stop lets the follower go slack" in text


def layout_panels():
    return json.loads((ROOT / "foxglove/elbo_twin.json").read_text())["configById"]


def test_the_layout_has_a_release_button_next_to_stop():
    layout = json.loads((ROOT / "foxglove/elbo_twin.json").read_text())
    panel = layout["configById"]["CallService!release"]
    assert panel["serviceName"] == "/pipeline/release" and panel["buttonText"] == "Release"
    assert "Support the follower first" in panel["buttonTooltip"] and "slack" in panel["buttonTooltip"]
    assert '"CallService!release"' in json.dumps(layout["layout"]) and json.dumps(layout["layout"]).count("CallService!stop") == 1


def test_teleoperate_and_record_say_the_follower_goes_slack_when_they_end():
    panels = layout_panels()
    assert "slack" in panels["CallService!teleoperate"]["buttonTooltip"]
    assert "slack" in panels["CallService!record"]["buttonTooltip"] and "episodes" in panels["CallService!record"]["buttonTooltip"]
    for name in ("replay", "rollout"):
        assert "press Release" in panels[f"CallService!{name}"]["buttonTooltip"]


@pytest.mark.parametrize("path", ["scripts/ui.py", "README.md", "pixi.toml", "foxglove/elbo_twin.json"])
def test_no_sentence_says_stop_lets_the_follower_go(path):
    text = (ROOT / path).read_text()
    for phrase in ("then press Stop", "press Stop again", "presses Stop", "press Stop with the arm supported", "a Stop while the status is holding"):
        assert phrase not in text, phrase


def test_replay_ends_with_the_follower_holding_and_teleoperate_and_record_do_not():
    assert "--robot.disable_torque_on_disconnect=false" in _task("replay")
    for name in ("teleoperate", "teleoperate-cameras", "record"):
        assert "disable_torque_on_disconnect" not in _task(name)


def test_the_replay_command_is_one_the_installed_lerobot_accepts(monkeypatch):
    pytest.importorskip("lerobot_robot_elbo")  # the arm plugin is not in the desk environment
    import draccus
    import jinja2
    import lerobot.scripts.lerobot_replay  # noqa: F401  registers the camera and robot types as the command does
    from lerobot.scripts.lerobot_replay import ReplayConfig

    line = jinja2.Template(_task("replay")).render({"name": "cube", "episode": "0"}).replace("\\\n", " ")
    line = line.replace("$ELBO_FOLLOWER_PORT", "/dev/null").replace("$HF_USER", "someone").replace(
        "$ELBO_CAMERAS", "{wrist: {type: opencv, index_or_path: /dev/null, width: 640, height: 480, fps: 30, fourcc: MJPG}}")
    program, *args = shlex.split(line)
    config = draccus.parse(ReplayConfig, args=args)
    assert program == "lerobot-replay" and config.robot.disable_torque_on_disconnect is False


def test_the_record_command_is_one_the_installed_lerobot_accepts_and_keeps_the_dataset_name():
    """lerobot-record appends a date and time to a new dataset's repo_id unless told not to; the upload must land in $HF_USER/<name>."""
    pytest.importorskip("lerobot_robot_elbo")  # the arm plugin is not in the desk environment
    import draccus
    import jinja2
    import lerobot.scripts.lerobot_record  # noqa: F401  registers the camera, robot and teleoperator types as the command does
    from lerobot.scripts.lerobot_record import RecordConfig

    values = {"task": "Pick up the cube", "name": "cube", "episodes": "5", "resume": "false", "display": "false", "private": "false"}
    line = jinja2.Template(_task("record")).render(values).replace("\\\n", " ")
    line = line.replace("$ELBO_FOLLOWER_PORT", "/dev/null").replace("$ELBO_LEADER_PORT", "/dev/null").replace("$HF_USER", "someone").replace(
        "$ELBO_CAMERAS", "{wrist: {type: opencv, index_or_path: /dev/null, width: 640, height: 480, fps: 30, fourcc: MJPG}}")
    check, record = line.split(" && ")
    assert shlex.split(check) == ["python", "scripts/datasets_hub.py", "check-new", "cube", "false"]  # never over a Hub dataset
    program, *args = shlex.split(record)
    config = draccus.parse(RecordConfig, args=args)
    assert program == "lerobot-record" and config.robot.type == "elbo_follower" and config.teleop.type == "elbo_leader"
    assert config.dataset.rgb_encoder.vcodec == "h264" and config.dataset.push_to_hub is True
    config.dataset.stamp_repo_id()  # what lerobot-record does before it creates a new dataset
    assert config.dataset.repo_id == "someone/cube" and str(config.dataset.root) == "datasets/cube"


def _gpu_task(name):
    return tomllib.loads((ROOT / "pixi.toml").read_text())["feature"]["gpu"]["tasks"][name]["cmd"]


@pytest.mark.parametrize("policy", ["act", "diffusion", "smolvla"])
def test_training_keeps_its_trackio_runs_on_this_computer(policy, monkeypatch):
    """LeRobot 0.7.1 tracks every run with Trackio and syncs it to a Hugging Face Space unless push_to_hub is false."""
    line = jinja2_render(_gpu_task("train"), {"name": "cube", "policy": policy, "steps": "100"})
    assert "--trackio.push_to_hub=false" in line and "--trackio.project=elbo_lerobot" in line
    if policy == "smolvla":  # its --policy.path is read from the Hub: not parsed here
        return
    pytest.importorskip("trackio")  # the training extra: only where the train task is
    import draccus
    import lerobot.scripts.lerobot_train  # noqa: F401  registers the policy types as the command does
    from lerobot.configs.train import TrainPipelineConfig

    program, *args = shlex.split(line.replace("$HF_USER", "someone"))
    monkeypatch.setattr(sys, "argv", [program, *args])  # LeRobot looks at the command line for --policy.path
    config = draccus.parse(TrainPipelineConfig, args=args)
    assert program == "lerobot-train" and config.policy.type == policy and config.dataset.repo_id == "someone/cube"
    assert (config.trackio.enable, config.trackio.push_to_hub, config.trackio.project) == (True, False, "elbo_lerobot")


def test_the_smolvla_rename_map_does_not_collide_with_a_recorded_key():
    """LeRobot 0.7.1 refuses a rename_map that gives two keys one name; the train and rollout tasks rename the wrist camera."""
    from lerobot.processor.rename_processor import rename_keys

    recorded = ["action", "observation.state", "observation.images.wrist", "timestamp", "frame_index", "episode_index", "index", "task_index"]
    for template in (_gpu_task("train"), _task("rollout")):
        line = jinja2_render(template, {"name": "cube", "policy": "smolvla", "server": "laptop", "task": "", "duration": "60", "display": "false"})
        rename_map = json.loads(re.search(r"--rename_map='([^']*)'", line).group(1))
        renamed = rename_keys(dict.fromkeys(recorded), rename_map)
        assert "observation.images.camera1" in renamed and "observation.images.wrist" not in renamed


def test_a_resumed_training_also_stays_on_this_computer():
    """A checkpoint saved by LeRobot 0.7.0 has no trackio.push_to_hub, which 0.7.1 would read as true."""
    assert "--trackio.push_to_hub=false" in _gpu_task("train-resume")


def jinja2_render(template: str, values: dict) -> str:
    import jinja2

    return jinja2.Template(template).render(values).replace("\\\n", " ")


def test_a_successful_follower_calibration_says_to_align_the_leader(pipeline, ui, backups):
    pipeline.run_fake("calibrate-follower", child=recalibrates(ui, "calibrate-follower")); pipeline.wait_idle()
    assert pipeline.wait_for_log("press Align leader")


# --- the calibration folder is ELBO_CALIBRATION_DIR everywhere ---


def test_the_leader_record_is_in_the_calibration_folder(ui, monkeypatch, tmp_path):
    monkeypatch.setenv("ELBO_CALIBRATION_DIR", str(tmp_path))
    assert ui.leader_record_path() == tmp_path / "elbo_tool/leader.json"


@pytest.mark.parametrize("name", ["calibrate-follower", "calibrate-leader", "align-leader", "_follower-calibration",
                                  "teleoperate", "teleoperate-cameras", "record"])
def test_every_task_finds_the_calibration_in_the_calibration_folder(name):
    cmd = _task(name)
    assert not re.search(r"(?<![.\w$/])calibration[/ ]|calibration_dir=calibration\b", cmd), cmd
    assert "$ELBO_CALIBRATION_DIR" in cmd


def test_touch_poses_writes_into_the_calibration_folder():
    assert 'os.environ.get("ELBO_CALIBRATION_DIR"' in (ROOT / "scripts/touch_poses.py").read_text()


@pytest.mark.parametrize("task", ["-x", " Pick", ".dot", ",a", "_a"])
def test_a_task_must_start_with_a_letter_or_digit(ui, task):
    with pytest.raises(ValueError, match="task"):
        ui.arguments("record", {"name": "cube", "task": task})


def test_an_empty_task_is_still_allowed_for_rollout(ui):
    assert ui.arguments("rollout", {"name": "cube", "server": "laptop"})["task"] == ""
