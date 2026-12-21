"""Datasets and Hugging Face: pull one back, check that it is fully uploaded, delete the local copy.

Imports no LeRobot, so it works in every pixi environment. A dataset's name is also its folder name, so every function
checks it before it touches anything.

Usage: python scripts/datasets_hub.py free <name>
       python scripts/datasets_hub.py check-new <name> <resume>   (the record task, before LeRobot starts)
"""

import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

from huggingface_hub import hf_hub_download, repo_exists, snapshot_download, upload_file
from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
STAMP = "meta/elbo_calibration.json"
DATASETS = Path("datasets")


def check_name(name: str) -> None:
    if not NAME.fullmatch(name) or name in (".", ".."):
        raise ValueError(f"Invalid dataset name {name!r}: use letters, digits, '_', '-' and '.', starting with a letter or digit.")


def require_account() -> None:
    if not os.environ.get("HF_USER"):
        raise RuntimeError("Set HF_USER in local.env.")


def repo_id(name: str) -> str:
    check_name(name)
    require_account()
    return f"{os.environ['HF_USER']}/{name}"


def ensure_local(name: str, root: Path = DATASETS, on_download=None) -> bool:
    """True if `root/name` exists or was downloaded; False if there is no such dataset on the Hub.

    `on_download()` is called once it is known that there is something to download. The download goes to `root/.partial/<name>` and is
    moved to `root/name` only when it is complete, so a download that fails, is interrupted or is cut off with the whole process
    (a restart, a power cut) never leaves a half-filled `root/name` that a later call would take for a whole dataset.
    """
    repo = repo_id(name)
    folder = root / name
    if folder.is_dir():
        return True
    staging = root / ".partial" / name
    shutil.rmtree(staging, ignore_errors=True)  # what an earlier, cut-off download left
    try:
        if not repo_exists(repo, repo_type="dataset"):
            return False
        if on_download:
            on_download()
        snapshot_download(repo, repo_type="dataset", local_dir=staging)
        os.replace(staging, folder)
    except RepositoryNotFoundError:
        shutil.rmtree(staging, ignore_errors=True)
        return False
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return True


def is_pushed(name: str, root: Path = DATASETS) -> bool:
    """True when the Hub's current meta/info.json has the same total_episodes as the local one. False on any error; never raises."""
    try:
        repo = repo_id(name)
        local = json.loads((root / name / "meta/info.json").read_text())["total_episodes"]
        with tempfile.TemporaryDirectory() as scratch:  # a fresh copy, not one from the cache
            remote = hf_hub_download(repo_id=repo, filename="meta/info.json", repo_type="dataset", local_dir=scratch, force_download=True)
            return local == json.loads(Path(remote).read_text())["total_episodes"]
    except Exception:
        return False


class UnreadableStamp(Exception):
    """The dataset's Hub repository has a calibration stamp that cannot be read."""


def hub_stamp(name: str) -> str | None:
    """The follower calibration id in the stamp of the dataset's Hub repository; None when the repository has no stamp.

    Raises when the Hub cannot be asked (network, account), and UnreadableStamp for a stamp that is there but cannot be read.
    """
    repo = repo_id(name)
    with tempfile.TemporaryDirectory() as scratch:  # a fresh copy, not one from the cache
        try:
            stamp = hf_hub_download(repo_id=repo, filename=STAMP, repo_type="dataset", local_dir=scratch, force_download=True)
        except EntryNotFoundError:
            return None
        try:
            return json.loads(Path(stamp).read_text())["follower"]
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise UnreadableStamp(f"the calibration stamp of {name} on Hugging Face cannot be read ({error})") from error


def hub_calibration(name: str) -> str | None:
    """hub_stamp for a warning (a dataset with no local copy): None on any error; never raises."""
    try:
        return hub_stamp(name)
    except Exception:
        return None


def local_calibration(root: Path) -> str | None:
    """The follower calibration id in a local dataset's stamp; None without a stamp. A stamp that cannot be read is its text."""
    try:
        return json.loads((root / STAMP).read_text())["follower"]
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError):
        return "unreadable"


def free(name: str, root: Path = DATASETS) -> None:
    """Delete the local copy, but only once the Hub holds as many episodes and the same calibration stamp.

    A recording that LeRobot uploaded but that ended with an error (e.g. a second Stop) has its stamp only here. A stamp the
    Hub lacks is uploaded first and then checked; a different stamp on the Hub is never overwritten. A lookup that fails is not
    taken for "no stamp there": free refuses.
    """
    check_name(name)
    if not is_pushed(name, root):
        raise RuntimeError(f"{name} is not fully on Hugging Face; nothing was deleted")
    if (local := local_calibration(root / name)) is not None:
        remote, failure = read_hub_stamp(name), ""
        if remote is None:
            try:
                upload_stamp(name, root)
            except Exception as error:
                failure = f" (the upload failed: {error})"
            remote = read_hub_stamp(name)
        if remote != local:
            found = f"the Hub has calibration {remote}, this copy {local}" if remote else f"this copy has calibration {local}, the Hub none"
            raise RuntimeError(f"The calibration stamp of {name} is not on Hugging Face yet; nothing was deleted: {found}{failure}.")
    shutil.rmtree(root / name)


def read_hub_stamp(name: str) -> str | None:
    """hub_stamp for free(): a lookup that fails or a stamp that cannot be read ends free() with nothing deleted."""
    try:
        return hub_stamp(name)
    except UnreadableStamp as error:
        raise RuntimeError(f"{str(error).capitalize()}; nothing was deleted.") from error
    except Exception as error:
        raise RuntimeError(f"Hugging Face could not be reached to read the calibration stamp of {name}; nothing was deleted ({error}).") from error


def check_new(name: str, resume: str) -> None:
    """Refuse a new recording (resume not "true") under a name Hugging Face already has: LeRobot would upload over it.
    A lookup that fails is not taken for "not there": it refuses too."""
    if resume.lower() == "true":
        return
    repo = repo_id(name)
    try:
        exists = repo_exists(repo, repo_type="dataset")
    except Exception as error:
        raise RuntimeError(f"Hugging Face could not be reached to check that {repo} does not exist yet; nothing was recorded ({error}).") from error
    if exists:
        pixi = f"pixi run -e {os.environ.get('PIXI_ENVIRONMENT_NAME', 'robot')}"  # the environment this recording runs in
        raise RuntimeError(f"{repo} is already on Hugging Face: a new recording would upload over it. Continue it instead: press Record "
                           f"in Foxglove with this name (it downloads the dataset first), or run `{pixi} hf download {repo} --repo-type "
                           f"dataset --local-dir datasets/{name}`, then `{pixi} record \"<task>\" {name} <episodes> true`. "
                           "Or choose another name.")


def upload_stamp(name: str, root: Path = DATASETS) -> None:
    """Add the calibration stamp to the dataset's repository (LeRobot uploaded the dataset before the stamp existed)."""
    upload_file(path_or_fileobj=root / name / STAMP, path_in_repo=STAMP, repo_id=repo_id(name), repo_type="dataset")


if __name__ == "__main__":
    if sys.argv[1:2] not in (["free"], ["check-new"]) or len(sys.argv) != {"free": 3, "check-new": 4}[sys.argv[1]]:
        sys.exit(__doc__)
    try:
        if sys.argv[1] == "check-new":
            check_new(*sys.argv[2:])
        else:
            free(sys.argv[2])
            print(f"Deleted datasets/{sys.argv[2]}; it is on Hugging Face.")
    except (RuntimeError, ValueError) as error:
        sys.exit(str(error))
