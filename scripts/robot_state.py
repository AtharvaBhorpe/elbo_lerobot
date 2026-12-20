"""Small facts about the robot computer: which calibration it holds and which software it runs.

Imports neither LeRobot nor the arm plugin, so it works in every pixi environment.
"""

import hashlib
import json
import re
import subprocess
from importlib import metadata
from pathlib import Path

STOPS_DATE = re.compile(r"\.(\d{4})(\d{2})(\d{2})T\d{6}Z\.stops\.json$")


def calibration_identity(record: Path) -> dict:
    """A short id of the motor values in a calibrator record, and the date of its newest stops file (or None).

    The id ignores everything but `motors`, so a note added to the file does not change it.
    """
    motors = json.loads(record.read_text())["motors"]
    digest = hashlib.sha256(json.dumps(motors, sort_keys=True).encode()).hexdigest()
    dates = [f"{m[1]}-{m[2]}-{m[3]}" for path in record.parent.glob(f"{record.stem}.*.stops.json") if (m := STOPS_DATE.search(path.name))]
    return {"id": digest[:8], "date": max(dates, default=None)}


def elbo_version() -> str:
    """The commit the installed elbo-description was built from, its version if it has none, or "not installed"."""
    try:
        dist = metadata.distribution("elbo-description")
    except metadata.PackageNotFoundError:
        return "not installed"
    try:
        if direct_url := dist.read_text("direct_url.json"):
            if commit := json.loads(direct_url).get("vcs_info", {}).get("commit_id"):
                return commit[:7]
    except (OSError, ValueError, AttributeError):  # unreadable or malformed: fall back to the version string
        pass
    return dist.version


def versions(workspace: Path) -> dict[str, str]:
    """What this computer runs: the workspace's git description and the elbo commit."""
    try:
        described = subprocess.run(["git", "-C", str(workspace), "describe", "--always", "--dirty"], capture_output=True, text=True).stdout.strip()
    except OSError:  # no git binary
        described = ""
    return {"elbo_lerobot": described or "unknown", "elbo": elbo_version()}


STAMP = "meta/elbo_calibration.json"


def stamp_dataset(root: Path, identity: str) -> None:
    """Note which follower calibration a dataset was recorded with. Written once: a dataset keeps its first stamp."""
    stamp = root / STAMP
    if not stamp.exists():
        stamp.parent.mkdir(parents=True, exist_ok=True)
        stamp.write_text(json.dumps({"follower": identity}))


def dataset_calibration(root: Path) -> str | None:
    """The follower calibration id a dataset was stamped with, or None if it has no (readable) stamp."""
    try:
        return json.loads((root / STAMP).read_text())["follower"]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def video_codec(root: Path) -> str | None:
    """The codec of a dataset's videos as `meta/info.json` records it, or None when the file does not say."""
    try:
        features = json.loads((root / "meta/info.json").read_text())["features"]
        codecs = [feature["info"]["video.codec"] for feature in features.values() if feature.get("dtype") == "video"]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    return codecs[0] if codecs else None
