"""The Foxglove server as the Pi runs it: bound to a chosen address, one stage at a time, no motor written while idle."""

import numpy as np
import pytest
from foxglove.messages import CompressedImage

twin = pytest.importorskip("lerobot_robot_elbo.twin")


def test_server_binds_to_the_configured_host(monkeypatch):
    seen = {}
    monkeypatch.setattr(twin.foxglove, "start_server", lambda **options: seen.update(options) or object())
    twin.Twin(host="100.64.0.7")
    assert seen["host"] == "100.64.0.7"


def test_server_binds_to_this_computer_only_by_default(monkeypatch):
    seen = {}
    monkeypatch.setattr(twin.foxglove, "start_server", lambda **options: seen.update(options) or object())
    twin.Twin()
    assert seen["host"] == "127.0.0.1"


def test_camera_frames_are_sent_as_jpeg(monkeypatch):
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
