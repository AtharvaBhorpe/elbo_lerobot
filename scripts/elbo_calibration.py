"""Turn the Elbo ROS workspace's calibration records into LeRobot calibration files.

The Elbo calibrator (`pixi run calibrate` in the Elbo ROS workspace) measures both stops of every
joint and stores, per motor, the zero tick (`center_tick`), the direction and the EEPROM range.

  follower <elbo.json> <out.json>
      Copy the follower's calibration into LeRobot's format. Nothing is written to the motors.

  leader <port> <leader_record.json> <follower_record.json> <out.json>
      LeRobot copies a leader angle to the follower as
          follower_tick = follower_mid + (leader_tick - leader_mid),   mid = (range_min + range_max) / 2
      so the leader's range is moved until both mids sit at the same angle from each arm's zero.
      Then the leader's zero pose is the follower's zero pose. The new range goes to the leader's
      motors (torque off) and to <out.json>. The gripper keeps its own range (0 to 100 % of travel).
"""

import json
import sys
from pathlib import Path

MAX_TICK = 4095
LEROBOT_KEYS = ("id", "drive_mode", "homing_offset", "range_min", "range_max")


def load_record(path: Path, task: str) -> dict:
    if not path.is_file():
        sys.exit(f"{path} does not exist. Run `pixi run {task}` first.")
    return json.loads(path.read_text())["motors"]


def lerobot_calibration(record: dict) -> dict:
    return {name: {key: item[key] for key in LEROBOT_KEYS} for name, item in record.items()}


def align_leader(leader: dict, follower: dict) -> dict:
    result = lerobot_calibration(leader)
    for name, lead in leader.items():
        fol = follower[name]
        if name == "gripper":
            # 0..100 % of each gripper's own travel; flip the leader if its ticks close the other way.
            result[name]["drive_mode"] = int(lead["direction"] != fol["direction"])
            continue
        if lead["direction"] != fol["direction"]:
            raise ValueError(f"{name}: leader and follower turn in opposite tick directions; LeRobot cannot mirror a joint")
        total = 2 * lead["center_tick"] + fol["range_min"] + fol["range_max"] - 2 * fol["center_tick"]
        width = fol["range_max"] - fol["range_min"]
        low = max(0, total - MAX_TICK, -((width - total) // 2))  # ceil((total - width) / 2)
        high = total - low
        if not 0 <= low < high <= MAX_TICK:
            raise ValueError(f"{name}: cannot centre the leader range on tick {total / 2}")
        result[name]["range_min"], result[name]["range_max"] = low, high
    return result


def write_leader_motors(port: str, calibration: dict) -> None:
    from lerobot.motors import MotorCalibration
    from lerobot_robot_elbo import elbo_bus

    wanted = {name: MotorCalibration(**values) for name, values in calibration.items()}
    bus = elbo_bus(port, {})
    bus.connect()
    try:
        bus.disable_torque()
        bus.write_calibration(wanted)
        stored = bus.read_calibration()
    finally:
        bus.disconnect(disable_torque=False)
    for name, cal in wanted.items():  # a Feetech motor has no drive-mode register, so that field is not compared
        got = stored[name]
        if (got.homing_offset, got.range_min, got.range_max) != (cal.homing_offset, cal.range_min, cal.range_max):
            sys.exit(f"{name}: the leader's motor reads back {got}, expected {cal}")


def write_json(path: Path, calibration: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(calibration, indent=4) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "follower":
        write_json(Path(sys.argv[3]), lerobot_calibration(load_record(Path(sys.argv[2]), "calibrate-follower")))
    elif sys.argv[1] == "leader":
        port, out = sys.argv[2], Path(sys.argv[5])
        leader = load_record(Path(sys.argv[3]), "calibrate-leader")
        follower = load_record(Path(sys.argv[4]), "calibrate-follower")
        calibration = align_leader(leader, follower)
        write_leader_motors(port, calibration)
        write_json(out, calibration)
        print(f"Leader aligned to the follower: wrote {out} and the leader's motors.")
    else:
        sys.exit(__doc__)
