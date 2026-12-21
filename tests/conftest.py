import json
import os
import signal
import sys
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def ui(monkeypatch):
    """scripts/ui.py imported with the port variables set; skipped where the arm plugin is not installed."""
    pytest.importorskip("lerobot_robot_elbo")
    monkeypatch.setenv("ELBO_FOLLOWER_PORT", "/dev/null")
    monkeypatch.setenv("ELBO_LEADER_PORT", "/dev/null")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import ui

    return ui


MOTORS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


class FakeBus:
    """Stands in for `elbo_bus(...)`: calling it gives the bus, and every method called on the bus is recorded.

    `torque` is what each motor's Torque_Enable reads (0: off); a method named in `failures` raises the given error.
    """

    def __init__(self):
        self.calls: list[str] = []
        self.call_args: list[tuple[str, tuple, dict]] = []  # (method, positional arguments, keyword arguments)
        self.torque = 0
        self.failures: dict[str, Exception] = {}

    def __call__(self, port, calibration, *args, **kwargs):
        return self

    def __getattr__(self, name):
        def method(*args, **kwargs):
            self.calls.append(name)
            self.call_args.append((name, args, kwargs))
            if name in self.failures:
                raise self.failures[name]
            if name == "sync_read":
                return {motor: self.torque if args[0] == "Torque_Enable" else 2048 for motor in MOTORS}

        return method


@pytest.fixture
def fake_bus(ui, monkeypatch):
    bus = FakeBus()
    monkeypatch.setattr(ui, "elbo_bus", bus)
    return bus


class FakeCamera:
    def __init__(self, *args):
        pass

    def read(self):
        return True, np.zeros((480, 640, 3), np.uint8)

    def release(self):
        pass


class PipelineHandle:
    """A `ui.Pipeline` with a fake server, arms and camera, and the ways a test reaches it."""

    def __init__(self, ui, pipeline, monkeypatch):
        self.ui, self.pipeline, self.monkeypatch = ui, pipeline, monkeypatch
        self.lines: list[str] = []  # every line the stage logged, so a test is not racing the lines that follow the one it waits for
        say = pipeline.say
        pipeline.say = lambda text, *args, **kwargs: (self.lines.append(text), say(text, *args, **kwargs))[1]

    def __getattr__(self, name):
        return getattr(self.pipeline, name)

    def call(self, name: str, request: dict) -> dict:
        """Invoke the handler of /pipeline/<name> the way the server would."""
        handler = self.pipeline.handlers()[name]
        return json.loads(handler(SimpleNamespace(payload=json.dumps(request).encode())))

    def run_fake(self, stage: str, child: list[str], timeout: float = 5, values: dict | None = None) -> None:
        """Run `child` in place of the stage's pixi command, as the main loop would; returns once the stage runs."""
        self.monkeypatch.setattr(self.ui, "command", lambda stage, values: child)
        self.pipeline.pending = True
        with warnings.catch_warnings():  # the server forks a stage from a threaded process, as it does in use
            warnings.simplefilter("ignore", DeprecationWarning)
            self.pipeline.run(stage, values or {})
        assert wait_until(lambda: self.pipeline.stage == stage, timeout)

    def wait_idle(self, timeout: float = 10) -> None:
        assert wait_until(lambda: not self.pipeline.stage, timeout), f"{self.pipeline.stage} did not end in {timeout} s"

    def wait_for_log(self, text: str, timeout: float = 5) -> bool:
        return wait_until(lambda: any(text in line for line in list(self.lines)), timeout)


def wait_until(condition, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return condition()


@pytest.fixture
def pipeline(ui, fake_bus, monkeypatch, tmp_path):
    """A Pipeline that serves nobody, reads fake arms and a fake camera, and holds a small calibration record."""
    records = {}
    for arm, path in {"follower": tmp_path / "elbo_tool/elbo.json", "leader": tmp_path / "elbo_tool/leader.json"}.items():
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps({"motors": {name: {"direction": 1, "center_tick": 2048} for name in MOTORS}}))
        records[arm] = ("/dev/null", path)
    monkeypatch.setattr(ui, "ARMS", records)
    monkeypatch.setattr(ui, "RELAY_SOCKET", str(tmp_path / "relay.sock"))
    monkeypatch.setattr(ui, "STAGE_FILE", tmp_path / "elbo-ui.stage")  # never the real one of a server running on this computer
    server_options = {}
    monkeypatch.setattr(ui.foxglove, "start_server", lambda **options: server_options.update(options) or SimpleNamespace(stop=lambda: None))
    monkeypatch.setattr(ui.cv2, "VideoCapture", FakeCamera)
    monkeypatch.setenv("ELBO_WRIST_CAM", "/dev/null")
    monkeypatch.setenv("HF_USER", "someone")
    monkeypatch.setattr(ui, "is_pushed", lambda name: False)  # no test asks the Hub
    monkeypatch.setattr(ui, "hub_calibration", lambda name: None)
    monkeypatch.delenv("ELBO_SET", raising=False)  # a calibrate stage in a test must not back up into the developer's repository
    monkeypatch.setenv("PIXI_ENVIRONMENT_NAME", "robot")  # the server's environment on the robot computer
    handle = PipelineHandle(ui, ui.Pipeline(), monkeypatch)
    handle.server_options = server_options
    handle.startup_calls = list(fake_bus.call_args)  # the look at the follower's torque; a test then sees only the calls it causes
    fake_bus.calls.clear()
    fake_bus.call_args.clear()
    handle.refresher.join()  # the first look at the datasets must not land in the middle of a test
    # the relay thread reads ui.RELAY_SOCKET when it first runs: wait for it, or it may bind the real socket after this test ends
    assert wait_until(lambda: (tmp_path / "relay.sock").exists(), 5), "the relay did not start"
    yield handle
    if handle.stage:  # a test that left a stage running
        try:
            os.killpg(handle.pid, signal.SIGKILL)
        except (ProcessLookupError, TypeError):  # it has just ended: its bookkeeping is running
            pass
        handle.wait_idle()
