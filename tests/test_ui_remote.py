"""The Foxglove server as the Pi runs it: bound to a chosen address, one stage at a time, no motor written while idle."""

import json
import tomllib
from pathlib import Path

import numpy as np
import pytest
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


def _task(name):
    return tomllib.loads((ROOT / "pixi.toml").read_text())["feature"]["arm"]["tasks"][name]["cmd"]


def test_update_stops_the_server_pulls_installs_and_starts_it_again():
    cmd = _task("update")
    order = ["systemctl --user stop elbo-ui", "git pull --ff-only", "pixi install -e robot", "pixi install -e calibrate",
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
    monkeypatch.setenv("ELBO_SET", "set1")
    monkeypatch.setenv("ELBO_CALIBRATION_REPO", str(tmp_path / "calibration_repo"))
    return calls


@pytest.mark.parametrize("stage", ["calibrate-follower", "calibrate-leader"])
def test_successful_calibration_is_backed_up(pipeline, backups, stage, tmp_path):
    pipeline.run_fake(stage, child=["true"])
    pipeline.wait_idle()
    assert backups == [(tmp_path / "calibration_repo", "set1", ROOT)]
    assert "backed up" in pipeline.last_line and "NOT" not in pipeline.last_line


def test_a_failed_backup_is_logged_and_the_server_goes_on(pipeline, ui, monkeypatch, backups):
    def broken(*args):
        raise RuntimeError("The backup is committed locally but not pushed to /x: no network")

    monkeypatch.setattr(ui, "backup", broken)
    pipeline.run_fake("calibrate-follower", child=["true"])
    pipeline.wait_idle()
    assert "NOT backed up" in pipeline.last_line and "no network" in pipeline.last_line
    pipeline.call("teleoperate", {})  # the server takes the next start


def test_a_backup_that_exits_is_logged_and_the_server_goes_on(pipeline, ui, monkeypatch, backups):
    monkeypatch.setattr(ui, "backup", lambda *args: exit("Invalid set name 'a/b'"))
    pipeline.run_fake("calibrate-leader", child=["true"])
    pipeline.wait_idle()
    assert "NOT backed up" in pipeline.last_line and "Invalid set name" in pipeline.last_line


def test_without_a_set_name_the_calibration_is_saved_but_not_backed_up(pipeline, backups, monkeypatch):
    monkeypatch.delenv("ELBO_SET")
    pipeline.run_fake("calibrate-follower", child=["true"])
    pipeline.wait_idle()
    assert backups == [] and "NOT backed up" in pipeline.last_line and "ELBO_SET" in pipeline.last_line


def test_a_calibration_that_fails_is_not_backed_up(pipeline, backups):
    pipeline.run_fake("calibrate-follower", child=["false"])
    pipeline.wait_idle()
    assert backups == [] and "exit code 1" in pipeline.last_line


def test_aligning_the_leader_is_not_backed_up(pipeline, backups):
    pipeline.run_fake("align-leader", child=["true"])
    pipeline.wait_idle()
    assert backups == []


def test_the_layout_has_a_button_for_each_recalibrate_service():
    panels = json.loads((ROOT / "foxglove/elbo_twin.json").read_text())["configById"]
    services = {panel["serviceName"]: panel for name, panel in panels.items() if name.startswith("CallService!")}
    for name in ("calibrate-follower", "calibrate-leader", "align-leader", "answer"):
        assert f"/pipeline/{name}" in services
    for name in ("calibrate-follower", "calibrate-leader"):
        assert json.loads(services[f"/pipeline/{name}"]["requestPayload"]) == {"confirm": "RECALIBRATE"}
    assert json.loads(services["/pipeline/answer"]["requestPayload"]) == {"text": ""}
