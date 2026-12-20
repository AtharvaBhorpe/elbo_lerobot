"""Live 3D twin of Elbo for the Foxglove app, served on ws://<host>:8765 (this computer only, unless a host is given).

Two copies of the Elbo model are shown on top of each other:

  follower   where the follower's motors are (solid)
  leader     where the follower is told to go (ghost): the leader's pose in teleoperation,
             the dataset's or the policy's command in replay and rollout

Foxglove draws each copy from a joint-angle topic, so angles go out in the model's radians.
The Elbo calibration record gives the tick of 0 rad and the direction of every motor.
"""

import json
import logging
import math
import os
import time
from importlib.resources import files
from multiprocessing.connection import Client
from pathlib import Path

import cv2
import foxglove
from foxglove.channels import CompressedImageChannel, FrameTransformsChannel, JointStatesChannel
from foxglove.messages import CompressedImage, FrameTransform, FrameTransforms, JointState, JointStates, Timestamp

ARMS = ("follower", "leader")
RAD_PER_TICK = 2 * math.pi / 4096
TICKS_PER_DEGREE = 4095 / 360  # LeRobot's degree scale
JPEG_QUALITY = 80  # a raw 640x480 frame is ~1 MB: too much for Wi-Fi at 30 fps
JAW_M_PER_RAD = 0.0115  # the two jaw joints follow the gripper in the model; Foxglove needs every joint listed
MODEL_URL = "package://elbo_description/urdf/elbo.urdf"
RELAY_SOCKET = f"{os.environ.get('XDG_RUNTIME_DIR', '/tmp')}/elbo_twin.sock"  # scripts/ui.py listens here


def follower_record_path() -> Path:
    return Path(os.environ["ELBO_CALIBRATION_DIR"]) / "elbo_tool" / "elbo.json"


def load_record(path: Path) -> dict:
    return json.loads(Path(path).read_text())["motors"]


def ticks_to_radians(ticks: dict[str, float], record: dict) -> dict[str, float]:
    """The Elbo calibrator's own formula: direction * (tick - center_tick) * RAD_PER_TICK."""
    return {name: record[name]["direction"] * (tick % 4096 - record[name]["center_tick"]) * RAD_PER_TICK for name, tick in ticks.items()}


def lerobot_to_ticks(values: dict[str, float], calibration: dict) -> dict[str, float]:
    """Undo LeRobot's units: degrees from the middle of the range for arm joints, 0 to 100 % for the gripper."""
    ticks = {}
    for name, value in values.items():
        cal = calibration[name]
        if name == "gripper":
            share = (100 - value if cal.drive_mode else value) / 100
            ticks[name] = cal.range_min + share * (cal.range_max - cal.range_min)
        else:
            ticks[name] = (cal.range_min + cal.range_max) / 2 + value * TICKS_PER_DEGREE
    return ticks


def _asset(uri: str) -> bytes | None:
    """Serve the Elbo model and its meshes from the installed elbo_description package."""
    root = Path(str(files("elbo_description"))).resolve()
    if uri == MODEL_URL:  # the exported model names its meshes by relative path; Foxglove fetches package:// URLs
        text = (root / "urdf/elbo.sim.urdf").read_text()
        text = text.replace('filename="../meshes/', 'filename="package://elbo_description/meshes/')
        # Foxglove 3.8 draws the gripper's gear far from the gripper once its joint turns. The jaws show the
        # gripper, so the gear is served as a fixed part.
        return text.replace('<joint name="gripper" type="revolute">', '<joint name="gripper" type="fixed">').encode()
    path = (root / uri.removeprefix("package://elbo_description/")).resolve()
    return path.read_bytes() if path.is_relative_to(root) and path.is_file() else None


class Twin:
    def __init__(self, host: str = "127.0.0.1", port: int = 8765, **server_options):
        self.server = foxglove.start_server(name="elbo", host=host, port=port, asset_handler=_asset, **server_options)
        self.joints = {arm: JointStatesChannel(f"/{arm}/joint_states") for arm in ARMS}
        self.frames = FrameTransformsChannel("/tf")
        self.images: dict[str, CompressedImageChannel] = {}
        self.shown: set[str] = set()  # an arm without data gets no frame, so Foxglove does not draw it

    def pose(self, arm: str, radians: dict[str, float]) -> None:
        now = Timestamp.from_epoch_secs(time.time())
        self.shown.add(arm)
        jaw = radians["gripper"] * JAW_M_PER_RAD
        joints = {**radians, "jaw_a_slide": jaw, "jaw_b_slide": -jaw}
        self.joints[arm].log(JointStates(timestamp=now, joints=[JointState(name=n, position=p) for n, p in joints.items()]))
        # Both models stand on the same spot, so a difference between the arms is visible at once.
        self.frames.log(FrameTransforms(transforms=[
            FrameTransform(timestamp=now, parent_frame_id="world", child_frame_id=f"{a}/base_link") for a in self.shown
        ]))

    def image(self, name: str, frame) -> None:
        """`frame` is RGB. It goes out as a JPEG, and is encoded only while someone watches."""
        channel = self.images.get(name) or self.images.setdefault(name, CompressedImageChannel(f"/camera/{name}"))
        if channel.has_sinks():
            ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if ok:
                channel.log(CompressedImage(timestamp=Timestamp.from_epoch_secs(time.time()), frame_id=name,
                                            data=jpeg.tobytes(), format="jpeg"))

    def stop(self) -> None:
        self.server.stop()


class Relay:
    """A Twin without a server: `pixi run ui` holds the one Foxglove connection and shows what is sent here."""

    def __init__(self):
        self.connection = Client(RELAY_SOCKET)

    def pose(self, arm: str, radians: dict[str, float]) -> None:
        self.connection.send(("pose", arm, radians))

    def image(self, name: str, frame) -> None:
        self.connection.send(("image", name, frame))

    def stop(self) -> None:
        self.connection.close()


class FollowerTwin:
    """What the ElboFollower class shows: its measured pose, its camera images and each command it gets."""

    def __init__(self, calibration: dict):
        self.calibration = calibration
        self.record = load_record(follower_record_path())
        try:
            self.twin = Relay()  # started from the Foxglove buttons
        except OSError:
            self.twin = Twin()  # started from a terminal: serve Foxglove directly

    @classmethod
    def start(cls, calibration: dict) -> "FollowerTwin | None":
        if os.environ.get("ELBO_TWIN") != "1":
            return None
        try:
            return cls(calibration)
        except Exception as error:  # the twin is a viewer: without it the arm must still run
            logging.warning("Foxglove twin is off: %s", error)
            return None

    def show(self, arm: str, values: dict) -> None:
        """`values` is a LeRobot observation or action: `<motor>.pos` numbers and, in an observation, camera images."""
        positions = {key.removesuffix(".pos"): float(value) for key, value in values.items() if key.endswith(".pos")}
        self.twin.pose(arm, ticks_to_radians(lerobot_to_ticks(positions, self.calibration), self.record))
        for key, value in values.items():
            if getattr(value, "ndim", 0) == 3 and value.shape[2] == 3:
                self.twin.image(key, value)

    def stop(self) -> None:
        self.twin.stop()
