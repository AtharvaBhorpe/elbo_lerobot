import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from elbo_calibration import align_leader, lerobot_calibration  # noqa: E402


def motor(id_, center, low, high, direction=1, homing=0):
    return {"id": id_, "drive_mode": 0, "homing_offset": homing, "range_min": low, "range_max": high,
            "center_tick": center, "direction": direction, "lower": -1.0, "upper": 1.0, "zero_method": "stops"}


def record(shift=0, gripper_direction=1):
    arm = {f"joint_{i}": motor(i, 2048 + shift, 1000 + shift, 3200 + shift) for i in range(1, 7)}
    return {**arm, "gripper": motor(7, 1200, 1192, 2644, gripper_direction)}


def test_follower_file_has_only_lerobot_fields():
    assert lerobot_calibration(record())["joint_3"] == {
        "id": 3, "drive_mode": 0, "homing_offset": 0, "range_min": 1000, "range_max": 3200}


def test_leader_zero_maps_to_follower_zero():
    follower, leader = record(), record(shift=-300)
    leader["joint_2"]["range_min"] += 250  # the leader's own range is narrower and off-centre
    aligned = align_leader(leader, follower)
    for name in ("joint_1", "joint_2"):
        leader_mid = (aligned[name]["range_min"] + aligned[name]["range_max"]) / 2
        follower_mid = (follower[name]["range_min"] + follower[name]["range_max"]) / 2
        for offset in (0, 400, -700):  # ticks away from each arm's zero
            follower_tick = follower_mid + (leader[name]["center_tick"] + offset - leader_mid)  # LeRobot's mapping
            assert follower_tick == follower[name]["center_tick"] + offset
        assert 0 <= aligned[name]["range_min"] < aligned[name]["range_max"] <= 4095


def test_leader_range_is_clipped_to_the_encoder():
    follower, leader = record(), record(shift=-1100)  # the follower's width would start below tick 0
    aligned = align_leader(leader, follower)["joint_1"]
    assert aligned["range_min"] >= 0
    assert aligned["range_min"] + aligned["range_max"] == 2 * (2048 - 1100) + 1000 + 3200 - 2 * 2048


def test_opposite_arm_joint_is_refused():
    leader = record()
    leader["joint_4"]["direction"] = -1
    with pytest.raises(ValueError, match="joint_4"):
        align_leader(leader, record())


def test_opposite_gripper_is_flipped_in_software():
    assert align_leader(record(gripper_direction=-1), record())["gripper"]["drive_mode"] == 1
    assert align_leader(record(), record())["gripper"]["drive_mode"] == 0


def test_lerobot_finds_both_elbo_classes(tmp_path):
    pytest.importorskip("lerobot_robot_elbo")  # the arm plugin is not in the desk environment
    from lerobot.robots.config import RobotConfig
    from lerobot.teleoperators.config import TeleoperatorConfig
    from lerobot.utils.import_utils import make_device_from_device_class, register_third_party_plugins

    register_third_party_plugins()
    for registry, kind in ((RobotConfig, "elbo_follower"), (TeleoperatorConfig, "elbo_leader")):
        config = registry.get_choice_class(kind)(port="/dev/null", id="test", calibration_dir=tmp_path)
        device = make_device_from_device_class(config)
        assert list(device.bus.motors) == ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6", "gripper"]
        assert [m.id for m in device.bus.motors.values()] == [1, 2, 3, 4, 5, 6, 7]
        with pytest.raises(RuntimeError, match="pixi run calibrate-"):
            device.calibrate()


def test_the_commands_factories_build_the_elbo_classes(tmp_path):
    """lerobot-record, -teleoperate, -replay and -rollout build their devices through these (0.7.1 passes arm_action_prefix)."""
    pytest.importorskip("lerobot_robot_elbo")  # the arm plugin is not in the desk environment
    from lerobot.robots import make_robot_from_config
    from lerobot.teleoperators import make_teleoperator_from_config
    from lerobot.utils.import_utils import register_third_party_plugins
    from lerobot_robot_elbo import ElboFollower, ElboFollowerConfig, ElboLeader, ElboLeaderConfig

    register_third_party_plugins()
    robot = make_robot_from_config(ElboFollowerConfig(port="/dev/null", id="test", calibration_dir=tmp_path))
    teleop = make_teleoperator_from_config(ElboLeaderConfig(port="/dev/null", id="test", calibration_dir=tmp_path),
                                           arm_action_prefix=getattr(robot, "arm_action_prefix", ""))
    assert type(robot) is ElboFollower and type(teleop) is ElboLeader
    assert robot.record_sent_action is False  # a recording saves the leader's action, as before 0.7.1


def test_twin_angles_match_the_calibrator_and_lerobot(tmp_path, monkeypatch):
    pytest.importorskip("lerobot_robot_elbo")  # the arm plugin is not in the desk environment
    from lerobot.motors import MotorCalibration
    from lerobot_robot_elbo import elbo_bus
    from lerobot_robot_elbo.twin import RAD_PER_TICK, lerobot_to_ticks, ticks_to_radians

    rec = record()
    rec["joint_2"]["direction"] = -1
    calibration = {name: MotorCalibration(**values) for name, values in lerobot_calibration(rec).items()}
    values = {"joint_1": 0.0, "joint_2": 30.0, "joint_6": -45.5, "gripper": 100.0}
    ticks = lerobot_to_ticks(values, calibration)
    assert ticks["joint_1"] == 2100 and ticks["gripper"] == 2644  # middle of 1000..3200; fully closed

    bus = elbo_bus("/dev/null", calibration)  # LeRobot's own conversion, which truncates to whole ticks
    for name, tick in ticks.items():
        motor_id = bus.motors[name].id
        assert abs(bus._unnormalize({motor_id: values[name]})[motor_id] - tick) < 1

    radians = ticks_to_radians(ticks, rec)
    assert radians["joint_1"] == pytest.approx(52 * RAD_PER_TICK)
    assert radians["joint_2"] == pytest.approx(-(2100 + 30 * 4095 / 360 - 2048) * RAD_PER_TICK)
    assert radians["gripper"] == pytest.approx(1444 * RAD_PER_TICK)


def test_twin_serves_the_model_with_fetchable_meshes(monkeypatch):
    pytest.importorskip("lerobot_robot_elbo")  # the arm plugin is not in the desk environment
    monkeypatch.delenv("ELBO_ROS_WS", raising=False)
    from lerobot_robot_elbo.twin import MODEL_URL, _asset

    model = _asset(MODEL_URL).decode()
    assert "../meshes/" not in model and 'filename="package://elbo_description/meshes/base.stl"' in model
    assert '<joint name="gripper" type="fixed">' in model  # see twin._asset
    assert _asset("package://elbo_description/meshes/base.stl")[:5] != b""


def test_twin_refuses_a_path_outside_the_package(monkeypatch, tmp_path):
    pytest.importorskip("lerobot_robot_elbo")  # the arm plugin is not in the desk environment
    from lerobot_robot_elbo import twin

    package = tmp_path / "pkg"
    (package / "meshes").mkdir(parents=True)
    (package / "meshes" / "part.stl").write_bytes(b"solid")
    (tmp_path / "secret.txt").write_text("secret")  # a real file the traversal would reach
    monkeypatch.setattr(twin, "files", lambda name: package)

    assert twin._asset("package://elbo_description/meshes/part.stl") == b"solid"
    assert twin._asset("package://elbo_description/../secret.txt") is None


def test_rollout_limits_reach_the_follower(tmp_path):
    """The rollout's --robot.max_relative_target and --robot.disable_torque_on_disconnect, as LeRobot's SO follower applies them.

    The command line gives the limit as a float (test_ui_remote checks that): LeRobot refuses an int when it clips."""
    pytest.importorskip("lerobot_robot_elbo")  # the arm plugin is not in the desk environment
    from lerobot_robot_elbo import MOTOR_IDS, ElboFollower, ElboFollowerConfig

    class Bus:  # every joint at 0 degrees; keeps what is written
        is_connected = True

        def sync_read(self, register, num_retry=0):
            return {name: 0.0 for name in MOTOR_IDS}

        def sync_write(self, register, values):
            self.written = (register, values)

        def disconnect(self, disable_torque):
            self.torque_off = disable_torque

    config = ElboFollowerConfig(port="/dev/null", id="test", calibration_dir=tmp_path, max_relative_target=5.0, disable_torque_on_disconnect=False)
    follower = ElboFollower(config)
    follower.bus = Bus()
    follower.guard = SimpleNamespace(limit=lambda start, goal: goal)  # tests/test_guard.py has the real one
    assert follower.send_action({f"{name}.pos": 40.0 for name in MOTOR_IDS}) == {f"{name}.pos": 5.0 for name in MOTOR_IDS}
    assert follower.bus.written == ("Goal_Position", {name: 5.0 for name in MOTOR_IDS})
    follower.disconnect()
    assert follower.bus.torque_off is False  # the follower keeps holding; the Foxglove server decides when it goes slack


def test_negative_servo_reading_is_wrapped():
    pytest.importorskip("lerobot_robot_elbo")  # the arm plugin is not in the desk environment
    from lerobot_robot_elbo.twin import ticks_to_radians

    record = {"joint_6": {"direction": 1, "center_tick": 2200}}
    assert ticks_to_radians({"joint_6": -2289}, record) == ticks_to_radians({"joint_6": 1807}, record)


def test_button_requests_become_pixi_commands(ui, monkeypatch, tmp_path):
    monkeypatch.setenv("PIXI_ENVIRONMENT_NAME", "robot")
    monkeypatch.delenv("PIXI_EXE", raising=False)  # pixi sets it in its tasks; see test_the_stages_run_the_pixi_that_runs_the_server

    def argv(stage, request):
        command = ui.command(stage, ui.arguments(stage, request))
        assert command[:4] == ["pixi", "run", "-e", "robot"]
        return command[4:]

    monkeypatch.chdir(tmp_path)
    assert argv("record", {"name": "cube", "episodes": 3}) == [
        "record", "Pick up the cube and place it in the bin", "cube", "3", "false", "false", "false"]
    assert argv("record", {"name": "cube", "private": "true"})[-1] == "true"
    assert argv("train", {"name": "cube"}) == ["train", "cube", "act", ""]
    assert argv("teleoperate", {}) == ["teleoperate"]
    assert argv("rollout", {"name": "cube", "server": "laptop"}) == ["rollout", "cube", "laptop", "act", "", "60", "false"]
    with pytest.raises(ValueError, match="nme"):
        argv("replay", {"nme": "cube"})
    with pytest.raises(ValueError, match="resume"):  # the UI decides it
        argv("record", {"resume": True})
    with pytest.raises(ValueError, match="needs"):
        argv("train", {})


def test_stage_arguments_come_from_the_arm_feature(ui):
    assert "task" in {item["arg"] for item in ui.TASKS["record"]["args"]}


def test_training_line_gives_numbers(ui):
    line = "INFO 2026-12-17 21:11:54 ot_train.py:894 step:2K smpl:16K loss:6.408 lr:1.0e-05 smp/s:34"
    assert ui.metrics(line) == {"step": 2000.0, "smpl": 16000.0, "loss": 6.408, "lr": 1e-05}
    assert ui.metrics("INFO Creating policy") is None


def test_nothing_points_at_the_ros_workspace():
    root = Path(__file__).parent.parent
    for name in ("pixi.toml", "scripts/local_env.sh", "plugin/lerobot_robot_elbo/twin.py", "scripts/ui.py"):
        text = (root / name).read_text()
        assert "ELBO_ROS_WS" not in text and "Projects/elbo/" not in text and "PYTHONPATH" not in text


def test_the_calibrator_runs_in_the_environment_of_its_task(ui):
    for name in ("calibrate-follower", "calibrate-leader"):
        cmd = ui.task_table()[name]["cmd"]
        assert cmd.startswith("python -m elbo_description.calibrate ") and "pixi" not in cmd


@pytest.mark.parametrize("arm, has_record, checks", [("follower", True, True), ("follower", False, False), ("leader", True, False)])
def test_check_arm_hands_a_calibrated_follower_to_the_calibrators_check(monkeypatch, tmp_path, arm, has_record, checks):
    """A follower without a record (a new arm) and the leader (aligned away from its record) keep the ping."""
    import os
    import runpy

    plugin = pytest.importorskip("lerobot_robot_elbo")
    if has_record:
        (tmp_path / "elbo_tool").mkdir()
        (tmp_path / "elbo_tool" / "elbo.json").write_text("{}")
    monkeypatch.setenv("ELBO_CALIBRATION_DIR", str(tmp_path))
    monkeypatch.setenv("ELBO_FOLLOWER_PORT", "/dev/follower")
    monkeypatch.setenv("ELBO_LEADER_PORT", "/dev/leader")
    monkeypatch.setattr(sys, "argv", ["check_arm.py", arm])

    class Called(Exception):
        pass

    def execv(path, args):
        raise Called(args)

    def elbo_bus(port, calibration):
        raise Called(["ping", port])

    monkeypatch.setattr(os, "execv", execv)
    monkeypatch.setattr(plugin, "elbo_bus", elbo_bus)  # no serial port is opened
    with pytest.raises(Called) as called:
        runpy.run_path(str(Path(__file__).parents[1] / "scripts" / "check_arm.py"))
    if checks:
        assert called.value.args[0][1:] == ["-m", "elbo_description.calibrate", "--port", "/dev/follower", "--robot-id", "elbo",
                                            "--calibration-dir", str(tmp_path / "elbo_tool"), "--check"]
    else:
        assert called.value.args[0] == ["ping", f"/dev/{arm}"]


def test_follower_record_is_read_from_this_workspace(monkeypatch, tmp_path):
    pytest.importorskip("lerobot_robot_elbo")  # the arm plugin is not in the desk environment
    from lerobot_robot_elbo import twin

    monkeypatch.setenv("ELBO_CALIBRATION_DIR", str(tmp_path))
    assert twin.follower_record_path() == tmp_path / "elbo_tool" / "elbo.json"
