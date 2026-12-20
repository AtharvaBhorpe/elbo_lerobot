"""Record follower poses in which the jaw tips touch the table. Read-only: nothing is written to a motor.

Usage: pixi run python scripts/touch_poses.py
"""

import json
import os
from pathlib import Path

from lerobot_robot_elbo import elbo_bus

POSES = [
    "gripper pointing straight DOWN, jaw tips on the table, arm reaching as FAR forward as it can",
    "gripper pointing straight DOWN, jaw tips on the table, as CLOSE to the base as it can",
    "gripper TILTED about 45 degrees forward, jaw tips on the table, at a middle distance",
]
OUT = Path(os.environ.get("ELBO_CALIBRATION_DIR") or "calibration") / "touch_poses.json"

bus = elbo_bus(os.environ["ELBO_FOLLOWER_PORT"], {})
bus.connect(handshake=False)
poses = []
try:
    for number, text in enumerate(POSES, 1):
        input(f"\nPose {number} of {len(POSES)}: {text}.\nHold it still and press Enter... ")
        poses.append(bus.sync_read("Present_Position", normalize=False, num_retry=2))
        print("  recorded", poses[-1])
finally:
    bus.disconnect(disable_torque=False)
OUT.parent.mkdir(exist_ok=True)
OUT.write_text(json.dumps(poses, indent=2) + "\n")
print(f"\nSaved {len(poses)} poses to {OUT}. Tell Claude you are done.")
