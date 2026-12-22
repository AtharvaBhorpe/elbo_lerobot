from types import SimpleNamespace

import pytest

plugin = pytest.importorskip("lerobot_robot_elbo")  # the arm plugin is not in the desk environment
from lerobot_robot_elbo.guard import MARGIN, SelfCollisionGuard  # noqa: E402

# Every joint's zero is the middle of its range, so LeRobot's degrees are the model's degrees.
CALIBRATION = {name: SimpleNamespace(drive_mode=0, range_min=2048 - 1200, range_max=2048 + 1200) for name in plugin.MOTOR_IDS}
RECORD = {name: {"direction": 1, "center_tick": 2048 if name != "gripper" else 2048 - 1200} for name in plugin.MOTOR_IDS}
ZERO = dict.fromkeys(plugin.MOTOR_IDS, 0.0)
# The arm folded on itself as it lies before and after a recording: the roll link is about 6 mm from the upper arm.
FOLDED = {**ZERO, "joint_2": -89.0, "joint_3": 87.0, "joint_4": 3.0, "joint_5": 40.0}


@pytest.fixture(scope="module")
def guard():
    return SelfCollisionGuard(CALIBRATION, RECORD)


def test_a_clear_goal_is_sent_unchanged(guard):
    goal = {**ZERO, "joint_1": 45.0, "joint_3": 60.0, "joint_6": 90.0, "gripper": 100.0}
    assert guard.limit(ZERO, goal) == goal
    assert guard.limit(ZERO, FOLDED) == FOLDED


def test_the_arm_stops_before_it_hits_itself_and_can_leave(guard, caplog):
    into = {**ZERO, "joint_3": 95.0}  # the gripper would be in the turret
    held = guard.limit(ZERO, into)
    assert 70 < held["joint_3"] < 84 and guard.clearance(held)[0] >= MARGIN  # the CAD's own check: clear at 80, contact at 84
    again = guard.limit(held, into)
    assert again["joint_3"] == pytest.approx(held["joint_3"], abs=1)
    assert [r.levelname for r in caplog.records] == ["WARNING"] and "turret" in caplog.text  # once, not at every step
    assert guard.limit(again, ZERO) == ZERO


def test_a_jump_through_an_obstacle_stops_in_front_of_it(guard, monkeypatch):
    """Both ends are clear, the way between them is not."""
    monkeypatch.setattr(guard, "clearance", lambda pose: (0.0 if 40 < pose["joint_2"] < 50 else MARGIN, "a and b"))
    assert guard.limit(ZERO, {**ZERO, "joint_2": 90.0})["joint_2"] == 40


def test_an_arm_that_starts_in_contact_can_only_move_out(guard):
    contact = {**ZERO, "joint_3": 86.0}
    assert guard.clearance(contact)[0] < 0
    assert guard.limit(contact, {**ZERO, "joint_3": 90.0}) == contact
    assert guard.limit(contact, ZERO) == ZERO


def test_a_goal_past_a_joints_stop_is_checked_where_the_servo_stops(guard):
    """The servo holds the goal inside its range; the pose there counts, not the one beyond."""
    beyond = {**ZERO, "joint_3": 300.0}
    assert guard.clearance(beyond) == guard.clearance({**ZERO, "joint_3": 1200 * 360 / 4095})


class Bus:
    is_connected = True

    def __init__(self, present):
        self.present = present

    def sync_read(self, register, num_retry=0):
        return dict(self.present)

    def sync_write(self, register, values):
        self.written = (register, values)


def follower(tmp_path, guard, present, **options):
    robot = plugin.ElboFollower(plugin.ElboFollowerConfig(port="/dev/null", id="test", calibration_dir=tmp_path, **options))
    robot.bus, robot.guard = Bus(present), guard
    return robot


def test_the_follower_sends_the_guarded_goal(tmp_path, guard):
    robot = follower(tmp_path, guard, ZERO)
    sent = robot.send_action({f"{name}.pos": value for name, value in {**ZERO, "joint_3": 95.0}.items()})
    assert 70 < sent["joint_3.pos"] < 84
    assert robot.bus.written == ("Goal_Position", {name.removesuffix(".pos"): value for name, value in sent.items()})


def test_the_step_limit_is_applied_before_the_guard(tmp_path, guard):
    robot = follower(tmp_path, guard, {**ZERO, "joint_3": 78.0}, max_relative_target=20.0)
    sent = robot.send_action({f"{name}.pos": value for name, value in {**ZERO, "joint_3": 150.0}.items()})
    assert 78 <= sent["joint_3.pos"] < 84


def test_without_its_calibration_record_the_follower_does_not_connect(tmp_path, monkeypatch):
    monkeypatch.setenv("ELBO_CALIBRATION_DIR", str(tmp_path))
    robot = follower(tmp_path, None, ZERO)
    monkeypatch.setattr(plugin.elbo.SOFollower, "connect", lambda *args: pytest.fail("the motors were switched on"))
    with pytest.raises(FileNotFoundError):
        robot.connect()
