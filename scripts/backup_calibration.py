"""Copy this computer's calibration and device settings to and from the private calibration repository.

Layout in the repository: sets/<set>/elbo_lerobot/calibration/ and sets/<set>/elbo_lerobot/local.env.

Usage: ELBO_SET=set1 pixi run backup-calibration     (or restore-calibration [--force])
The repository is ELBO_CALIBRATION_REPO (default ~/Projects/elbo_calibration); the calibration folder is
ELBO_CALIBRATION_DIR (default calibration/ in the workspace). restore refuses to replace a follower calibration
other than the backup's unless --force is given.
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

FOLLOWER_RECORD = Path("elbo_tool/elbo.json")  # in the calibration folder
GIT_TIMEOUT = 60  # seconds a git command may take: a stalled network must not hold the caller for ever


SET_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")


def check_set_name(set_name: str) -> None:
    """The name becomes a folder and a git pathspec: `..` or `a/b` would reach outside sets/<name>."""
    if not SET_NAME.fullmatch(set_name):
        sys.exit(f"Invalid set name {set_name!r}: use letters, digits, '-' and '_' only, starting with a letter or digit.")


def calibration_set() -> str:
    """The set this computer belongs to (ELBO_SET)."""
    if not (set_name := os.environ.get("ELBO_SET")):
        sys.exit("ELBO_SET is not set. Put e.g. ELBO_SET=set1 in local.env, or set it for this command.")
    return set_name


def check_repo(repo: Path) -> None:
    if not (repo / ".git").exists():
        sys.exit(f"No calibration repository at {repo}. Clone it there, or set ELBO_CALIBRATION_REPO.")


def calibration_repo() -> Path:
    """The private calibration repository (ELBO_CALIBRATION_REPO, default ~/Projects/elbo_calibration); exits when it is not cloned."""
    repo = Path(os.environ.get("ELBO_CALIBRATION_REPO") or Path.home() / "Projects" / "elbo_calibration")
    check_repo(repo)
    return repo


def git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    """Run git in the repository, never asking for a password or an ssh passphrase and never for longer than GIT_TIMEOUT; a failure raises with git's own reason."""
    argv = ["git", "-C", str(repo), *args]
    try:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=GIT_TIMEOUT, env={**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_SSH_COMMAND": os.environ.get("GIT_SSH_COMMAND", "ssh -o BatchMode=yes")})
    except subprocess.TimeoutExpired:
        done = subprocess.CompletedProcess(argv, 124, "", f"git did not finish within {GIT_TIMEOUT} s (is the network down?)")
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


def backup(repo: Path, set_name: str, workspace: Path, calibration: Path | None = None) -> None:
    """Copy the calibration folder (default workspace/calibration) and local.env into the repository, commit them with the
    follower's identity, and push."""
    check_repo(repo)
    check_set_name(set_name)
    calibration = calibration or workspace / "calibration"
    target = repo / "sets" / set_name / "elbo_lerobot"
    shutil.rmtree(target / "calibration", ignore_errors=True)  # a file removed here is removed in the backup too
    target.mkdir(parents=True, exist_ok=True)
    shutil.copytree(calibration, target / "calibration")
    if (workspace / "local.env").is_file():
        shutil.copy2(workspace / "local.env", target / "local.env")
    git(repo, "add", "--", f"sets/{set_name}")
    if git(repo, "status", "--porcelain", "--", f"sets/{set_name}").stdout.strip():
        record = calibration / FOLLOWER_RECORD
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


def identity_or_unreadable(record: Path) -> str:
    try:
        return calibration_identity(record)["id"]
    except (OSError, ValueError, KeyError, TypeError):
        return "unreadable"


def restore(repo: Path, set_name: str, workspace: Path, calibration: Path | None = None, force: bool = False) -> None:
    """Copy a set's calibration into the calibration folder (default workspace/calibration). An existing local.env is kept.

    A follower calibration here that differs from the backup's (calibrated since, from a terminal, and never backed up) is
    not replaced unless `force`.
    """
    check_repo(repo)
    check_set_name(set_name)
    calibration = calibration or workspace / "calibration"
    if has_remote(repo):
        git(repo, "pull", "--ff-only")
    source = repo / "sets" / set_name / "elbo_lerobot"
    if not source.is_dir():
        known = sorted(path.name for path in (repo / "sets").glob("*") if path.is_dir())
        sys.exit(f"No set '{set_name}' in {repo}. Sets there: {', '.join(known) or 'none'}.")
    mine, theirs = calibration / FOLLOWER_RECORD, source / "calibration" / FOLLOWER_RECORD
    if not force and mine.is_file():
        here, backed_up = identity_or_unreadable(mine), identity_or_unreadable(theirs) if theirs.is_file() else "none"
        if here != backed_up:
            sys.exit(f"This computer has follower calibration {here}; the backup of {set_name} has {backed_up}. Nothing was changed. "
                     f"Keep this one with `pixi run backup-calibration`, or replace it with `pixi run restore-calibration --force`.")
    shutil.copytree(source / "calibration", calibration, dirs_exist_ok=True)
    if (source / "local.env").is_file() and not (workspace / "local.env").exists():
        shutil.copy2(source / "local.env", workspace / "local.env")


if __name__ == "__main__":
    if sys.argv[1:] not in (["backup"], ["restore"], ["restore", "--force"]):
        sys.exit("Usage: python scripts/backup_calibration.py backup | restore [--force]")
    set_name, repo = calibration_set(), calibration_repo()
    workspace = Path(os.environ["PIXI_PROJECT_ROOT"]) if "PIXI_PROJECT_ROOT" in os.environ else Path(__file__).parents[1]
    calibration = Path(os.environ.get("ELBO_CALIBRATION_DIR") or workspace / "calibration")
    if sys.argv[1] == "backup":
        backup(repo, set_name, workspace, calibration)
    else:
        restore(repo, set_name, workspace, calibration, force=sys.argv[2:] == ["--force"])
