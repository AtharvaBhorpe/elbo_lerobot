"""The laptop's policy server: fill deploy/policy_server.yaml for one trained policy and serve it on this computer's Tailscale address.

The Pi's `rollout` sends the follower's observations here and gets actions back. Prints the request to paste beside
the Rollout button in Foxglove, then runs `lerobot-policy-server` until Ctrl-C.

Usage: python scripts/serve_policy.py <name> <policy> <checkpoint>
"""

import json
import os
import re
import string
import subprocess
import sys
from pathlib import Path

TEMPLATE = Path(__file__).parents[1] / "deploy/policy_server.yaml"
PORT = 7447  # the same in the Pi's rollout task
CAMERA = {"act": "wrist", "smolvla": "camera1"}  # policy: its name for the wrist camera (the train task renames it for SmolVLA)
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")  # a dataset name, so the deployment is one Zenoh key segment


def check_policy(policy: str) -> None:
    if policy == "diffusion":
        raise ValueError("Diffusion cannot run through the policy server. Use act or smolvla.")
    if policy not in CAMERA:
        raise ValueError(f"Unknown policy {policy!r}. Use act or smolvla.")


def check(name: str, policy: str) -> None:
    check_policy(policy)
    if not NAME.fullmatch(name):
        raise ValueError(f"Invalid name {name!r}: use letters, digits, '_', '-' and '.', starting with a letter or digit.")


def fill(name: str, policy: str, checkpoint: Path) -> str:
    """The server configuration for the policy trained on dataset `name`, loaded from the `checkpoint` folder (its pretrained_model)."""
    check(name, policy)
    template = string.Template(TEMPLATE.read_text())
    return template.substitute(deployment=f"{policy}_{name}", checkpoint=json.dumps(str(checkpoint)), camera=CAMERA[policy])


def server_command(config: Path, address: str) -> list[str]:
    return ["lerobot-policy-server", f"--config_path={config}", f"--zenoh.listen_endpoints=[tcp/{address}:{PORT}]"]


def request(name: str, policy: str, address: str) -> str:
    """What the Rollout button in Foxglove sends: the Pi asks `server` for the deployment `<policy>_<name>`."""
    return json.dumps({"name": name, "policy": policy, "server": address})


def main(argv: list[str]) -> None:
    name, policy, checkpoint = argv
    try:
        check(name, policy)
    except ValueError as error:
        sys.exit(str(error))
    folder = Path("outputs/train", f"{policy}_{name}", "checkpoints", checkpoint, "pretrained_model").resolve()
    if not folder.is_dir():  # LeRobot would take the path for a Hugging Face repository and look it up there
        sys.exit(f"No trained policy in {folder}. Train it first: pixi run -e desk train {name} {policy}")
    try:
        address = subprocess.run(["tailscale", "ip", "-4"], capture_output=True, text=True, check=True, timeout=10).stdout.split()[0]
    except (OSError, subprocess.SubprocessError, IndexError) as error:
        sys.exit(f"This computer's Tailscale address is unknown; is Tailscale running? ({error})")
    config = Path("outputs/serve", f"{policy}_{name}.yaml").resolve()
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(fill(name, policy, folder))
    print(f"Paste this beside the Rollout button in Foxglove: {request(name, policy, address)}", flush=True)
    command = server_command(config, address)
    os.execvp(command[0], command)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(sys.argv[1:])
