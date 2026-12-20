import json
import os
import shutil
from importlib import metadata
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from backup_calibration import backup, restore  # noqa: E402
from robot_state import calibration_identity, video_codec, versions  # noqa: E402



@pytest.fixture(autouse=True)
def isolated_git(monkeypatch, tmp_path):
    """No test depends on this machine's git identity or global git configuration."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "no-gitconfig"))
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", "/dev/null")
    monkeypatch.setenv("HOME", str(tmp_path))


def git(*args, cwd):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout


def test_identity_changes_only_with_the_motor_values(tmp_path):
    record = tmp_path / "elbo.json"
    record.write_text(json.dumps({"motors": {"joint_1": {"center_tick": 2048}}, "note": "a"}))
    first = calibration_identity(record)
    record.write_text(json.dumps({"motors": {"joint_1": {"center_tick": 2048}}, "note": "b"}))
    assert calibration_identity(record)["id"] == first["id"] and len(first["id"]) == 8
    record.write_text(json.dumps({"motors": {"joint_1": {"center_tick": 2049}}}))
    assert calibration_identity(record)["id"] != first["id"]


def test_identity_matches_the_rule_shared_with_elbo(tmp_path):
    record = tmp_path / "elbo.json"
    record.write_text(json.dumps({"motors": {"joint_1": {"center_tick": 2048}}}))
    assert calibration_identity(record)["id"] == "4d810c15"  # the harness set's plan pins the same value in `elbo`


def test_identity_date_comes_from_the_stops_file(tmp_path):
    (tmp_path / "elbo.json").write_text('{"motors": {}}')
    (tmp_path / "elbo.20261217T172912Z.stops.json").write_text("{}")
    (tmp_path / "elbo.20261101T000000Z.stops.json").write_text("{}")
    (tmp_path / "elbo.20261219T000000Z.servo-before.json").write_text("{}")  # the calibrator's recovery data, not a stops file
    assert calibration_identity(tmp_path / "elbo.json")["date"] == "2026-12-17"


def test_identity_date_is_none_without_a_stops_file(tmp_path):
    (tmp_path / "elbo.json").write_text('{"motors": {}}')
    assert calibration_identity(tmp_path / "elbo.json")["date"] is None


def test_versions_names_both_repositories(tmp_path):
    git("init", "-q", cwd=tmp_path)
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "x", cwd=tmp_path)
    found = versions(tmp_path)
    assert set(found) == {"elbo_lerobot", "elbo"}
    assert found["elbo_lerobot"] == git("describe", "--always", "--dirty", cwd=tmp_path).strip()
    assert found["elbo"]  # a commit prefix, a version string, or "not installed" in the desk environment


class FakeDistribution:
    version = "1.2.3"

    def __init__(self, direct_url):
        self.direct_url = direct_url

    def read_text(self, name):
        assert name == "direct_url.json"
        return self.direct_url


def fake_install(monkeypatch, direct_url):
    monkeypatch.setattr(metadata, "distribution", lambda name: FakeDistribution(direct_url))


def test_elbo_version_is_the_first_seven_characters_of_the_commit(monkeypatch, tmp_path):
    fake_install(monkeypatch, json.dumps({"vcs_info": {"commit_id": "af5bc5ff6aa45a8bd83d21e1e46e26319aa4b845"}}))
    assert versions(tmp_path)["elbo"] == "af5bc5f"


def test_elbo_version_falls_back_to_the_version_string(monkeypatch, tmp_path):
    fake_install(monkeypatch, None)
    assert versions(tmp_path)["elbo"] == "1.2.3"


def test_elbo_version_when_not_installed(monkeypatch, tmp_path):
    def missing(name):
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(metadata, "distribution", missing)
    assert versions(tmp_path)["elbo"] == "not installed"


def test_versions_survive_a_malformed_direct_url_and_a_missing_git(monkeypatch, tmp_path):
    fake_install(monkeypatch, "{not json")
    monkeypatch.setenv("PATH", "")
    assert versions(tmp_path) == {"elbo_lerobot": "unknown", "elbo": "1.2.3"}


def make_workspace(root: Path, follower: str, local_env: str | None = "SERIAL=1\n") -> Path:
    (root / "calibration/elbo_tool").mkdir(parents=True)
    (root / "calibration/elbo_tool/elbo.json").write_text(follower)
    (root / "calibration/elbo_tool/elbo.20261217T172912Z.stops.json").write_text("{}")
    (root / "calibration/elbo_tool/leader.json").write_text('{"motors": {}}')
    (root / "calibration/leader.json").write_text("{}")
    if local_env is not None:
        (root / "local.env").write_text(local_env)
    return root


@pytest.fixture
def remote(tmp_path):
    """A private calibration repository: a clone whose origin is a local bare repository."""
    bare = tmp_path / "remote.git"
    git("init", "-q", "--bare", "-b", "main", str(bare), cwd=tmp_path)
    repo = tmp_path / "elbo_calibration"
    git("clone", "-q", str(bare), str(repo), cwd=tmp_path)
    return bare, repo


def test_backup_then_restore_round_trips(tmp_path, remote, monkeypatch):
    bare, repo = remote
    monkeypatch.setenv("GIT_AUTHOR_NAME", "t")
    monkeypatch.setenv("GIT_AUTHOR_EMAIL", "t@t")
    monkeypatch.setenv("GIT_COMMITTER_NAME", "t")
    monkeypatch.setenv("GIT_COMMITTER_EMAIL", "t@t")
    a_ws = make_workspace(tmp_path / "a", '{"motors": {"joint_1": {"center_tick": 2048}}}')
    backup(repo, "set1", a_ws)
    message = git("log", "-1", "--format=%B", cwd=bare)
    identity = calibration_identity(a_ws / "calibration/elbo_tool/elbo.json")["id"]
    assert "set1" in message and identity in message

    other = tmp_path / "other_clone"
    git("clone", "-q", str(bare), str(other), cwd=tmp_path)
    b_ws = tmp_path / "b"
    b_ws.mkdir()
    restore(other, "set1", b_ws)
    assert (b_ws / "calibration/elbo_tool/elbo.json").read_text() == (a_ws / "calibration/elbo_tool/elbo.json").read_text()
    assert (b_ws / "calibration/leader.json").is_file() and (b_ws / "local.env").is_file()


def test_backup_with_no_change_makes_no_commit(tmp_path, remote):
    bare, repo = remote
    ws = make_workspace(tmp_path / "a", '{"motors": {}}')
    backup(repo, "set1", ws)
    before = git("rev-list", "--count", "HEAD", cwd=repo)
    backup(repo, "set1", ws)
    assert git("rev-list", "--count", "HEAD", cwd=repo) == before


def test_backup_commits_without_a_configured_git_identity(tmp_path, remote):
    bare, repo = remote  # the autouse fixture removed every global git identity
    backup(repo, "set1", make_workspace(tmp_path / "a", '{"motors": {}}'))
    assert git("log", "-1", "--format=%an", cwd=bare).strip() == "set1"


def test_backup_stages_only_its_own_set(tmp_path, remote):
    bare, repo = remote
    (repo / "README.md").write_text("notes\n")
    git("add", "README.md", cwd=repo)
    backup(repo, "set1", make_workspace(tmp_path / "a", '{"motors": {}}'))
    assert "README.md" not in git("show", "--name-only", "--format=", "HEAD", cwd=repo)
    assert "README.md" in git("status", "--short", cwd=repo)


def test_a_failed_push_is_reported_not_swallowed(tmp_path, remote):
    bare, repo = remote
    git("remote", "set-url", "origin", str(tmp_path / "gone.git"), cwd=repo)
    with pytest.raises(RuntimeError, match="committed locally but not pushed"):
        backup(repo, "set1", make_workspace(tmp_path / "a", '{"motors": {}}'))
    assert "set1" in git("log", "-1", "--format=%B", cwd=repo)


def test_restore_keeps_an_existing_local_env(tmp_path, remote):
    bare, repo = remote
    backup(repo, "set1", make_workspace(tmp_path / "a", '{"motors": {}}'))
    b_ws = tmp_path / "b"
    b_ws.mkdir()
    (b_ws / "local.env").write_text("MINE=1\n")
    restore(repo, "set1", b_ws)
    assert (b_ws / "local.env").read_text() == "MINE=1\n"
    assert (b_ws / "calibration/leader.json").is_file()


def test_restore_of_an_unknown_set_lists_the_sets_that_exist(tmp_path, remote):
    bare, repo = remote
    backup(repo, "set1", make_workspace(tmp_path / "a", '{"motors": {}}'))
    with pytest.raises(SystemExit) as stop:
        restore(repo, "set9", tmp_path / "b")
    assert "set9" in str(stop.value) and "set1" in str(stop.value)


def test_missing_calibration_names_the_restore_task(ui, tmp_path, capsys):
    with pytest.raises(SystemExit):
        ui.require_calibration({"follower": ("p", tmp_path / "none.json")})
    assert "restore-calibration" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["..", "a/b", "", ".hidden", "-x"])
@pytest.mark.parametrize("function", [backup, restore])
def test_a_bad_set_name_touches_nothing(tmp_path, remote, function, name):
    bare, repo = remote
    backup(repo, "set1", make_workspace(tmp_path / "a", '{"motors": {}}'))
    ws = make_workspace(tmp_path / "b", '{"motors": {}}')
    before = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*") if ".git" not in p.parts)
    head = git("rev-parse", "HEAD", cwd=repo)
    with pytest.raises(SystemExit, match="Invalid set name"):
        function(repo, name, ws)
    assert sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*") if ".git" not in p.parts) == before
    assert git("rev-parse", "HEAD", cwd=repo) == head


def test_backup_rebases_onto_what_another_computer_pushed(tmp_path, remote):
    bare, repo_a = remote
    repo_b = tmp_path / "clone_b"
    git("clone", "-q", str(bare), str(repo_b), cwd=tmp_path)  # made before A pushes
    backup(repo_a, "set1", make_workspace(tmp_path / "a", '{"motors": {}}'))
    backup(repo_b, "set2", make_workspace(tmp_path / "b", '{"motors": {}}'))
    assert git("ls-tree", "--name-only", "main:sets", cwd=bare).split() == ["set1", "set2"]
    assert git("status", "--short", cwd=repo_b) == ""


def test_a_rebase_that_cannot_complete_is_aborted_and_reported(tmp_path, remote):
    bare, repo_a = remote
    repo_b = tmp_path / "clone_b"
    git("clone", "-q", str(bare), str(repo_b), cwd=tmp_path)
    backup(repo_a, "set1", make_workspace(tmp_path / "a", '{"motors": {"x": 1}}'))
    with pytest.raises(RuntimeError, match="committed locally but not pushed"):
        backup(repo_b, "set1", make_workspace(tmp_path / "b", '{"motors": {"x": 2}}'))  # the same set from two computers: conflict
    assert git("status", "--short", cwd=repo_b) == "" and not (repo_b / ".git/rebase-merge").exists()


def test_backup_and_restore_refuse_a_directory_that_is_not_a_repository(tmp_path):
    missing = tmp_path / "not_cloned"
    for action in (backup, restore):
        with pytest.raises(SystemExit, match="No calibration repository"):
            action(missing, "set1", make_workspace(tmp_path / f"w_{action.__name__}", '{"motors": {}}'))
    assert not missing.exists()


def test_a_stalled_git_push_is_reported_as_not_pushed_and_never_asks_for_a_password(tmp_path, remote, monkeypatch):
    import backup_calibration

    bare, repo = remote
    real_git = shutil.which("git")
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "git").write_text(f'#!/bin/sh\ncase "$*" in *ls-remote*) echo "prompt=$GIT_TERMINAL_PROMPT" > {tmp_path}/seen; exec sleep 20;; esac\nexec {real_git} "$@"\n')
    (fake / "git").chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake}:{os.environ['PATH']}")
    monkeypatch.setattr(backup_calibration, "GIT_TIMEOUT", 0.5)
    with pytest.raises(RuntimeError, match="committed locally but not pushed.*did not finish"):
        backup(repo, "set1", make_workspace(tmp_path / "a", '{"motors": {}}'))
    assert "set1" in git("log", "-1", "--format=%B", cwd=repo)
    assert (tmp_path / "seen").read_text().strip() == "prompt=0"


@pytest.mark.parametrize("info, codec", [
    ({"features": {"observation.state": {"dtype": "float32"}, "observation.images.wrist": {"dtype": "video", "info": {"video.codec": "av1"}}}}, "av1"),
    ({"features": {"observation.images.wrist": {"dtype": "video", "info": {}}}}, None),
    ({"features": {}}, None),
    ({}, None),
])
def test_the_video_codec_is_read_from_the_dataset_info(tmp_path, info, codec):
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta/info.json").write_text(json.dumps(info))
    assert video_codec(tmp_path) == codec


def test_a_missing_or_damaged_info_file_has_no_codec(tmp_path):
    assert video_codec(tmp_path) is None
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta/info.json").write_text("{")
    assert video_codec(tmp_path) is None


def test_git_never_waits_for_an_ssh_prompt(tmp_path, remote, monkeypatch):
    bare, repo = remote
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "git").write_text(f'#!/bin/sh\necho "ssh=$GIT_SSH_COMMAND" >> {tmp_path}/seen\nexec {shutil.which("git")} "$@"\n')
    (fake / "git").chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake}:{os.environ['PATH']}")
    monkeypatch.delenv("GIT_SSH_COMMAND", raising=False)
    backup(repo, "set1", make_workspace(tmp_path / "a", '{"motors": {}}'))
    assert set((tmp_path / "seen").read_text().split("\n")) == {"ssh=ssh -o BatchMode=yes", ""}
    (tmp_path / "seen").unlink()
    monkeypatch.setenv("GIT_SSH_COMMAND", "ssh -i mykey")  # the user's own setting stays
    backup(repo, "set1", make_workspace(tmp_path / "b", '{"motors": {"a": 1}}'))
    assert set((tmp_path / "seen").read_text().split("\n")) == {"ssh=ssh -i mykey", ""}


# --- restore does not overwrite another calibration; the calibration folder is ELBO_CALIBRATION_DIR ---


def test_restore_refuses_to_replace_another_follower_calibration(tmp_path, remote, capsys):
    bare, repo = remote
    backup(repo, "set1", make_workspace(tmp_path / "a", '{"motors": {"x": 1}}'))
    b_ws = make_workspace(tmp_path / "b", '{"motors": {"x": 2}}')  # calibrated here since, from a terminal
    mine = calibration_identity(b_ws / "calibration/elbo_tool/elbo.json")["id"]
    theirs = calibration_identity(tmp_path / "a/calibration/elbo_tool/elbo.json")["id"]
    with pytest.raises(SystemExit) as stop:
        restore(repo, "set1", b_ws)
    assert mine in str(stop.value) and theirs in str(stop.value) and "--force" in str(stop.value)
    assert (b_ws / "calibration/elbo_tool/elbo.json").read_text() == '{"motors": {"x": 2}}'
    restore(repo, "set1", b_ws, force=True)
    assert (b_ws / "calibration/elbo_tool/elbo.json").read_text() == '{"motors": {"x": 1}}'


def test_restore_over_the_same_calibration_needs_no_force(tmp_path, remote):
    bare, repo = remote
    backup(repo, "set1", make_workspace(tmp_path / "a", '{"motors": {"x": 1}}'))
    b_ws = make_workspace(tmp_path / "b", '{"motors": {"x": 1}}')
    restore(repo, "set1", b_ws)


def test_restore_refuses_over_a_damaged_follower_calibration_unless_forced(tmp_path, remote):
    bare, repo = remote
    backup(repo, "set1", make_workspace(tmp_path / "a", '{"motors": {"x": 1}}'))
    b_ws = make_workspace(tmp_path / "b", '{"mot')
    with pytest.raises(SystemExit, match="unreadable"):
        restore(repo, "set1", b_ws)


def test_backup_and_restore_use_the_calibration_folder_they_are_given(tmp_path, remote):
    bare, repo = remote
    elsewhere = make_workspace(tmp_path / "elsewhere", '{"motors": {"x": 1}}') / "calibration"
    workspace = tmp_path / "ws"
    workspace.mkdir()
    backup(repo, "set1", workspace, elsewhere)
    assert (repo / "sets/set1/elbo_lerobot/calibration/elbo_tool/elbo.json").read_text() == '{"motors": {"x": 1}}'
    target = tmp_path / "target_calibration"
    restore(repo, "set1", workspace, target)
    assert (target / "elbo_tool/elbo.json").read_text() == '{"motors": {"x": 1}}' and not (workspace / "calibration").exists()


def run_script(tmp_path, *args, calibration):
    env = {**os.environ, "ELBO_SET": "set1", "ELBO_CALIBRATION_REPO": str(tmp_path / "elbo_calibration"),
           "PIXI_PROJECT_ROOT": str(tmp_path / "b"), "ELBO_CALIBRATION_DIR": str(calibration)}
    script = Path(__file__).parent.parent / "scripts/backup_calibration.py"
    return subprocess.run([sys.executable, str(script), *args], env=env, capture_output=True, text=True)


def test_the_command_line_restore_takes_force_and_the_calibration_folder(tmp_path, remote):
    bare, repo = remote
    backup(repo, "set1", make_workspace(tmp_path / "a", '{"motors": {"x": 1}}'))
    calibration = make_workspace(tmp_path / "b", '{"motors": {"x": 2}}') / "calibration"
    refused = run_script(tmp_path, "restore", calibration=calibration)
    assert refused.returncode != 0 and "--force" in refused.stderr
    assert run_script(tmp_path, "restore", "--forse", calibration=calibration).returncode != 0
    assert (calibration / "elbo_tool/elbo.json").read_text() == '{"motors": {"x": 2}}'
    forced = run_script(tmp_path, "restore", "--force", calibration=calibration)
    assert forced.returncode == 0, forced.stderr
    assert (calibration / "elbo_tool/elbo.json").read_text() == '{"motors": {"x": 1}}'


def test_the_restore_task_passes_force_on():
    import tomllib
    task = tomllib.loads((Path(__file__).parent.parent / "pixi.toml").read_text())["feature"]["arm"]["tasks"]["restore-calibration"]
    assert task["args"] == [{"arg": "force", "default": ""}] and task["cmd"].endswith("restore {{ force }}")
