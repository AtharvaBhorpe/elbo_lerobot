"""Check that all seven Elbo motors answer on a bus and print their raw positions. Read-only: torque is not touched.

Move one joint by hand and run it again to see which arm is on the port.
A follower with a calibration record gets the calibrator's read-only check instead, which also compares the calibration
stored in each motor with the record and shows alarms. The leader is not: align-leader moves its range away from its record.

Usage: pixi run check-arm follower|leader|<port>
"""

import os
import sys
from pathlib import Path

from lerobot_robot_elbo import MOTOR_IDS, elbo_bus

arg = sys.argv[1] if len(sys.argv) > 1 else "follower"
port = {"follower": os.environ["ELBO_FOLLOWER_PORT"], "leader": os.environ["ELBO_LEADER_PORT"]}.get(arg, arg)
record = Path(os.environ["ELBO_CALIBRATION_DIR"]) / "elbo_tool" / "elbo.json"
if arg == "follower" and record.is_file():
    os.execv(sys.executable, [sys.executable, "-m", "elbo_description.calibrate", "--port", port, "--robot-id", "elbo",
                              "--calibration-dir", str(record.parent), "--check"])

bus = elbo_bus(port, {})
bus.connect(handshake=False)
try:
    found = sorted(MOTOR_IDS[name] for name in MOTOR_IDS if bus.ping(name, num_retry=2) is not None)
    print(f"{port}: motor IDs found {found}")
    if found != sorted(MOTOR_IDS.values()):
        sys.exit("Elbo has IDs 1 to 7. Check power, the daisy chain, and that this is an Elbo arm.")
    positions = bus.sync_read("Present_Position", normalize=False, num_retry=2)
    for name, pos in positions.items():
        print(f"  {name:<8} {pos:>5}")
    print("OK: all 7 motors respond.")
finally:
    bus.disconnect(disable_torque=False)
