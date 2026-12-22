"""LeRobot classes for the Elbo arm: six arm joints and a gripper, Feetech ST3215, servo IDs 1 to 7.

Both classes are LeRobot's SO follower and leader with Elbo's motor table. They do not calibrate:
the Elbo ROS workspace owns the calibration (`pixi run calibrate-follower`, `calibrate-leader`),
so ROS, MoveIt and LeRobot all read the same zero and limits.
"""

from dataclasses import dataclass

from lerobot.cameras import make_cameras_from_configs
from lerobot.motors import Motor, MotorCalibration, MotorNormMode, SerialMotorsBus
from lerobot.robots.config import RobotConfig
from lerobot.robots.robot import Robot
from lerobot.robots.so_follower.config_so_follower import SOFollowerConfig
from lerobot.robots.so_follower.so_follower import SOFollower
from lerobot.robots.utils import ensure_safe_goal_position
from lerobot.teleoperators.config import TeleoperatorConfig
from lerobot.teleoperators.so_leader.config_so_leader import SOLeaderConfig
from lerobot.teleoperators.so_leader.so_leader import SOLeader
from lerobot.teleoperators.teleoperator import Teleoperator
from lerobot.utils.decorators import check_if_not_connected

from .guard import SelfCollisionGuard
from .twin import FollowerTwin, follower_record_path, load_record

# The same names and IDs as the Elbo ROS workspace (elbo_description/calibration.py).
MOTOR_IDS = {"joint_1": 1, "joint_2": 2, "joint_3": 3, "joint_4": 4, "joint_5": 5, "joint_6": 6, "gripper": 7}


class ElboBus(SerialMotorsBus):
    def _normalize(self, ids_values: dict[int, int]) -> dict[int, float]:
        # Turned below tick 0, an ST3215 counts on into negative numbers until the next power-up.
        return super()._normalize({id_: value % 4096 for id_, value in ids_values.items()})


def elbo_bus(port: str, calibration: dict[str, MotorCalibration], use_degrees: bool = True) -> SerialMotorsBus:
    body = MotorNormMode.DEGREES if use_degrees else MotorNormMode.RANGE_M100_100
    motors = {
        name: Motor(motor_id, "sts3215", MotorNormMode.RANGE_0_100 if name == "gripper" else body)
        for name, motor_id in MOTOR_IDS.items()
    }
    return ElboBus(port=port, motors=motors, calibration=calibration)


def _refuse_calibration(device, task: str) -> None:
    raise RuntimeError(
        f"{device}: the motors do not hold the calibration in {device.calibration_fpath}. "
        f"LeRobot does not calibrate Elbo; run `pixi run {task}`."
    )


@RobotConfig.register_subclass("elbo_follower")
@dataclass
class ElboFollowerConfig(RobotConfig, SOFollowerConfig):
    # The servo's factory gain. LeRobot's 16 is softer and leaves the follower about twice as far from its command.
    position_p_coefficient: int = 32


class ElboFollower(SOFollower):
    config_class = ElboFollowerConfig
    name = "elbo_follower"

    def __init__(self, config: ElboFollowerConfig):
        Robot.__init__(self, config)  # not SOFollower's: it would build the SO-101 motor table
        self.config = config
        self.bus = elbo_bus(config.port, self.calibration, config.use_degrees)
        self.cameras = make_cameras_from_configs(config.cameras)
        self.twin = None
        self.guard = None  # set by connect; no goal is sent without it
        self.sent = None  # the last goal

    def calibrate(self) -> None:
        _refuse_calibration(self, "calibrate-follower")

    # The Foxglove twin (twin.py): every task that uses the follower shows it, with no change to the task.
    def connect(self, calibrate: bool = True) -> None:
        if not self.config.use_degrees:
            raise ValueError(f"{self}: the self-collision guard needs use_degrees=true")
        self.guard = SelfCollisionGuard(self.calibration, load_record(follower_record_path()))
        self.sent = None
        super().connect(calibrate)
        self.twin = FollowerTwin.start(self.bus.calibration)

    def get_observation(self):
        observation = super().get_observation()
        if self.twin:
            self.twin.show("follower", observation)
        return observation

    # LeRobot's own send_action, with the guard between its step limit and the write: the step limit moves each
    # joint by itself, so it can turn a clear goal into one that is not.
    @check_if_not_connected
    def send_action(self, action):
        if self.twin:
            self.twin.show("leader", action)
        goal = {key.removesuffix(".pos"): value for key, value in action.items() if key.endswith(".pos")}
        limit = self.config.max_relative_target
        if limit is not None or self.sent is None:
            present = self.bus.sync_read("Present_Position", num_retry=self.config.num_read_retries)
            self.sent = self.sent or present
        if limit is not None:
            goal = ensure_safe_goal_position({name: (value, present[name]) for name, value in goal.items()}, limit)
        self.sent = self.guard.limit(self.sent, {**self.sent, **goal})
        self.bus.sync_write("Goal_Position", self.sent)
        return {f"{name}.pos": value for name, value in self.sent.items()}

    def disconnect(self) -> None:
        super().disconnect()
        if self.twin:
            self.twin.stop()


@TeleoperatorConfig.register_subclass("elbo_leader")
@dataclass
class ElboLeaderConfig(TeleoperatorConfig, SOLeaderConfig):
    pass


class ElboLeader(SOLeader):
    config_class = ElboLeaderConfig
    name = "elbo_leader"

    def __init__(self, config: ElboLeaderConfig):
        Teleoperator.__init__(self, config)
        self.config = config
        self.bus = elbo_bus(config.port, self.calibration, config.use_degrees)

    def calibrate(self) -> None:
        _refuse_calibration(self, "calibrate-leader")
