"""Copy this computer's calibration and device settings to and from the private calibration repository.

Layout in the repository: sets/<set>/elbo_lerobot/calibration/ and sets/<set>/elbo_lerobot/local.env.

Usage: ELBO_SET=set1 pixi run backup-calibration     (or restore-calibration)
The repository is ELBO_CALIBRATION_REPO (default ~/Projects/elbo_calibration).
"""

import os
import re
import shutil
import socket
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from robot_state import calibration_identity  # noqa: E402

FOLLOWER_RECORD = Path("calibration/elbo_tool/elbo.json")


SET_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")


def check_set_name(set_name: str) -> None:
    """The name becomes a folder and a git pathspec: `..` or `a/b` would reach outside sets/<name>."""
    if not SET_NAME.fullmatch(set_name):
        sys.exit(f"Invalid set name {set_name!r}: use letters, digits, '-' and '_' only, starting with a letter or digit.")


def git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    """Run git in the repository; a failure raises with git's own reason."""
    done = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    if check and done.returncode:
        raise RuntimeError(f"git {' '.join(args)} failed in {repo}: {done.stderr.strip()}")
    return done


def has_remote(repo: Path) -> bool:
    return bool(git(repo, "remote").stdout.strip())


def author_options(repo: Path, set_name: str) -> list[str]:
    """A fresh robot computer has no git identity: commit as the set, from this host."""
    if all(git(repo, "config", key, check=False).stdout.strip() for key in ("user.name", "user.email")):
        return []
    return ["-c", f"user.name={set_name}", "-c", f"user.email={set_name}@{socket.gethostname()}"]


def backup(repo: Path, set_name: str, workspace: Path) -> None:
    """Copy calibration/ and local.env into the repository, commit them with the follower's identity, and push."""
    check_set_name(set_name)
    target = repo / "sets" / set_name / "elbo_lerobot"
    shutil.rmtree(target / "calibration", ignore_errors=True)  # a file removed here is removed in the backup too
    target.mkdir(parents=True, exist_ok=True)
    shutil.copytree(workspace / "calibration", target / "calibration")
    if (workspace / "local.env").is_file():
        shutil.copy2(workspace / "local.env", target / "local.env")
    git(repo, "add", "--", f"sets/{set_name}")
    if git(repo, "status", "--porcelain", "--", f"sets/{set_name}").stdout.strip():
        record = workspace / FOLLOWER_RECORD
        identity = calibration_identity(record)["id"] if record.is_file() else "none"
        message = f"Back up calibration of {set_name} (follower calibration {identity})"
        git(repo, *author_options(repo, set_name), "commit", "-m", message, "--", f"sets/{set_name}")
    if has_remote(repo):
        integrate_and_push(repo, set_name)


def integrate_and_push(repo: Path, set_name: str) -> None:
    """Rebase onto what other computers pushed (their folders differ from ours), then push."""
    def unpushed(reason: str) -> RuntimeError:
        return RuntimeError(f"The backup is committed locally but not pushed to {repo}: {reason}")

    heads = git(repo, "ls-remote", "--heads", "origin", check=False)
    if heads.returncode:
        raise unpushed(heads.stderr.strip())
    if heads.stdout.strip():  # an empty remote has nothing to rebase onto
        pulled = git(repo, *author_options(repo, set_name), "pull", "--rebase", "--autostash", "origin", check=False)
        if pulled.returncode:
            git(repo, "rebase", "--abort", check=False)  # leave the repository clean
            raise unpushed(pulled.stderr.strip() or pulled.stdout.strip())
    pushed = git(repo, "push", "origin", "HEAD", check=False)
    if pushed.returncode:
        raise unpushed(pushed.stderr.strip())


def restore(repo: Path, set_name: str, workspace: Path) -> None:
    """Copy a set's calibration into the workspace. An existing local.env is kept."""
    check_set_name(set_name)
    if has_remote(repo):
        git(repo, "pull", "--ff-only")
    source = repo / "sets" / set_name / "elbo_lerobot"
    if not source.is_dir():
        known = sorted(path.name for path in (repo / "sets").glob("*") if path.is_dir())
        sys.exit(f"No set '{set_name}' in {repo}. Sets there: {', '.join(known) or 'none'}.")
    shutil.copytree(source / "calibration", workspace / "calibration", dirs_exist_ok=True)
    if (source / "local.env").is_file() and not (workspace / "local.env").exists():
        shutil.copy2(source / "local.env", workspace / "local.env")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("backup", "restore"):
        sys.exit("Usage: python scripts/backup_calibration.py backup|restore")
    if not (set_name := os.environ.get("ELBO_SET")):
        sys.exit("ELBO_SET is not set. Put e.g. ELBO_SET=set1 in local.env, or set it for this command.")
    repo = Path(os.environ.get("ELBO_CALIBRATION_REPO") or Path.home() / "Projects" / "elbo_calibration")
    if not (repo / ".git").exists():
        sys.exit(f"No calibration repository at {repo}. Clone it there, or set ELBO_CALIBRATION_REPO.")
    workspace = Path(os.environ["PIXI_PROJECT_ROOT"]) if "PIXI_PROJECT_ROOT" in os.environ else Path(__file__).parents[1]
    {"backup": backup, "restore": restore}[sys.argv[1]](repo, set_name, workspace)
