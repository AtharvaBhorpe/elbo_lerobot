"""Check that all seven Elbo motors answer on a bus and print their raw positions. Read-only: torque is not touched.

Move one joint by hand and run it again to see which arm is on the port.

Usage: pixi run check-arm follower|leader|<port>
"""

import os
import sys

from lerobot_robot_elbo import MOTOR_IDS, elbo_bus

arg = sys.argv[1] if len(sys.argv) > 1 else "follower"
port = {"follower": os.environ["ELBO_FOLLOWER_PORT"], "leader": os.environ["ELBO_LEADER_PORT"]}.get(arg, arg)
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
