"""Datasets and Hugging Face: pulling, checking and freeing. Every Hub function is replaced; nothing here touches the network."""

import json
import sys
import threading
from pathlib import Path

import httpx
import pytest
from huggingface_hub.errors import RemoteEntryNotFoundError, RepositoryNotFoundError

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import datasets_hub  # noqa: E402
from robot_state import dataset_calibration, stamp_dataset  # noqa: E402


@pytest.fixture(autouse=True)
def account(monkeypatch):
    monkeypatch.setenv("HF_USER", "someone")


@pytest.fixture(autouse=True)
def repository_exists(monkeypatch):
    monkeypatch.setattr(datasets_hub, "repo_exists", lambda repo, repo_type: True)


def not_found() -> RepositoryNotFoundError:
    return RepositoryNotFoundError("no such repository", response=httpx.Response(404, request=httpx.Request("GET", "https://huggingface.co/x")))


def no_such_file() -> RemoteEntryNotFoundError:
    return RemoteEntryNotFoundError("no such file", response=httpx.Response(404, request=httpx.Request("GET", "https://huggingface.co/x")))


def write_info(root: Path, episodes: int) -> None:
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "meta/info.json").write_text(json.dumps({"total_episodes": episodes}))


def hub_has(monkeypatch, episodes: int | None, seen: list | None = None):
    """The Hub's meta/info.json says `episodes` (None: the file cannot be read)."""
    def fake_download(repo_id, filename, repo_type, local_dir, force_download):
        assert (repo_id, filename, repo_type) == ("someone/cube", "meta/info.json", "dataset") and force_download  # the current file, not a cached one
        if episodes is None:
            raise OSError("no network")
        write_info(Path(local_dir), episodes)
        return str(Path(local_dir) / filename)

    monkeypatch.setattr(datasets_hub, "hf_hub_download", fake_download)


def test_ensure_local_downloads_a_dataset_that_is_only_on_the_hub(tmp_path, monkeypatch):
    def fake_download(repo, repo_type, local_dir):
        assert (repo, repo_type) == ("someone/cube", "dataset")
        write_info(Path(local_dir), 3)

    monkeypatch.setattr(datasets_hub, "snapshot_download", fake_download)
    assert datasets_hub.ensure_local("cube", tmp_path) and (tmp_path / "cube/meta/info.json").is_file()


def test_ensure_local_does_not_download_what_is_here(tmp_path, monkeypatch):
    write_info(tmp_path / "cube", 1)
    monkeypatch.setattr(datasets_hub, "snapshot_download", lambda *args, **kwargs: pytest.fail("downloaded"))
    assert datasets_hub.ensure_local("cube", tmp_path)


def test_ensure_local_is_false_for_a_name_that_exists_nowhere(tmp_path, monkeypatch):
    def missing(repo, repo_type, local_dir):
        Path(local_dir).mkdir(parents=True)  # the library may have made the folder before it found out
        raise not_found()

    monkeypatch.setattr(datasets_hub, "snapshot_download", missing)
    assert datasets_hub.ensure_local("nope", tmp_path) is False and not (tmp_path / "nope").exists()


@pytest.mark.parametrize("failure", [OSError("connection lost"), KeyboardInterrupt()])
def test_a_failed_download_leaves_no_half_dataset(tmp_path, monkeypatch, failure):
    def broken(repo, repo_type, local_dir):
        write_info(Path(local_dir), 3)  # half of the files arrived
        raise failure

    monkeypatch.setattr(datasets_hub, "snapshot_download", broken)
    with pytest.raises(type(failure)):
        datasets_hub.ensure_local("cube", tmp_path)
    assert not (tmp_path / "cube").exists()


def test_free_refuses_a_dataset_that_is_not_pushed(tmp_path, monkeypatch):
    write_info(tmp_path / "cube", 5)
    hub_has(monkeypatch, 3)
    with pytest.raises(RuntimeError, match="cube is not fully on Hugging Face; nothing was deleted"):
        datasets_hub.free("cube", tmp_path)
    assert (tmp_path / "cube").is_dir()


def test_free_deletes_a_dataset_that_is_pushed(tmp_path, monkeypatch):
    write_info(tmp_path / "cube", 5)
    hub_has(monkeypatch, 5)
    datasets_hub.free("cube", tmp_path)
    assert not (tmp_path / "cube").exists()


@pytest.fixture
def stamp_hub(monkeypatch):
    """The Hub's calibration stamp: `state["hub"]` (None: none there). An upload puts the local stamp there unless `state["fail"]`.

    `state["unreachable"]`: the lookups that fail as a lost network does (1: the first one, 2: the one after the upload).
    """
    state = {"hub": None, "fail": None, "uploads": [], "keep": False, "unreachable": set(), "lookups": 0}

    def upload(name, root):
        state["uploads"].append(name)
        if state["fail"]:
            raise state["fail"]
        if not state["keep"]:
            state["hub"] = dataset_calibration(root / name)

    def lookup(name):
        state["lookups"] += 1
        if state["lookups"] in state["unreachable"]:
            raise OSError("no network")
        return state["hub"]

    monkeypatch.setattr(datasets_hub, "hub_stamp", lookup)
    monkeypatch.setattr(datasets_hub, "upload_stamp", upload)
    return state


def test_free_deletes_a_dataset_whose_stamp_is_on_the_hub(tmp_path, monkeypatch, stamp_hub):
    write_info(tmp_path / "cube", 5)
    stamp_dataset(tmp_path / "cube", "aaaaaaaa")
    hub_has(monkeypatch, 5)
    stamp_hub["hub"] = "aaaaaaaa"
    datasets_hub.free("cube", tmp_path)
    assert not (tmp_path / "cube").exists() and stamp_hub["uploads"] == []


def test_free_uploads_a_stamp_the_hub_lacks_and_deletes_once_it_is_there(tmp_path, monkeypatch, stamp_hub):
    """A recording ended with a second Stop: LeRobot uploaded it but exited non-zero, so the stamp stayed here only."""
    write_info(tmp_path / "cube", 5)
    stamp_dataset(tmp_path / "cube", "aaaaaaaa")
    hub_has(monkeypatch, 5)
    datasets_hub.free("cube", tmp_path)
    assert not (tmp_path / "cube").exists() and stamp_hub["uploads"] == ["cube"]


@pytest.mark.parametrize("case", ["upload fails", "upload does not show", "hub has another"])
def test_free_refuses_while_the_stamp_is_not_on_the_hub(tmp_path, monkeypatch, stamp_hub, case):
    write_info(tmp_path / "cube", 5)
    stamp_dataset(tmp_path / "cube", "aaaaaaaa")
    hub_has(monkeypatch, 5)
    if case == "upload fails":
        stamp_hub["fail"] = OSError("no network")
    elif case == "upload does not show":
        stamp_hub["keep"] = True
    else:
        stamp_hub["hub"] = "bbbbbbbb"
    with pytest.raises(RuntimeError, match="calibration stamp of cube is not on Hugging Face yet; nothing was deleted"):
        datasets_hub.free("cube", tmp_path)
    assert (tmp_path / "cube/meta/elbo_calibration.json").is_file()
    assert stamp_hub["uploads"] == ([] if case == "hub has another" else ["cube"])  # another stamp there is never overwritten


@pytest.mark.parametrize("hub", [None, "bbbbbbbb"])
def test_free_refuses_when_the_hub_cannot_be_reached_to_read_the_stamp(tmp_path, monkeypatch, stamp_hub, hub):
    """A failed lookup is not "no stamp there": uploading then could overwrite another stamp on the Hub."""
    write_info(tmp_path / "cube", 5)
    stamp_dataset(tmp_path / "cube", "aaaaaaaa")
    hub_has(monkeypatch, 5)
    stamp_hub["hub"], stamp_hub["unreachable"] = hub, {1}
    with pytest.raises(RuntimeError, match="Hugging Face could not be reached.*nothing was deleted"):
        datasets_hub.free("cube", tmp_path)
    assert stamp_hub["uploads"] == [] and (tmp_path / "cube/meta/elbo_calibration.json").is_file()


def test_free_refuses_when_the_hub_cannot_be_reached_after_the_upload(tmp_path, monkeypatch, stamp_hub):
    write_info(tmp_path / "cube", 5)
    stamp_dataset(tmp_path / "cube", "aaaaaaaa")
    hub_has(monkeypatch, 5)
    stamp_hub["unreachable"] = {2}
    with pytest.raises(RuntimeError, match="Hugging Face could not be reached.*nothing was deleted"):
        datasets_hub.free("cube", tmp_path)
    assert stamp_hub["uploads"] == ["cube"] and (tmp_path / "cube").is_dir()


def test_the_hub_stamp_is_none_only_when_the_hub_has_none(monkeypatch):
    def missing(**kwargs):
        raise no_such_file()

    monkeypatch.setattr(datasets_hub, "hf_hub_download", missing)
    assert datasets_hub.hub_stamp("cube") is None

    def offline(**kwargs):
        raise OSError("no network")

    monkeypatch.setattr(datasets_hub, "hf_hub_download", offline)
    with pytest.raises(OSError):
        datasets_hub.hub_stamp("cube")


def test_free_never_overwrites_a_hub_stamp_it_cannot_read(tmp_path, monkeypatch):
    write_info(tmp_path / "cube", 5)
    stamp_dataset(tmp_path / "cube", "aaaaaaaa")

    def download(repo_id, filename, repo_type, local_dir, force_download):
        (Path(local_dir) / "meta").mkdir(parents=True)
        (Path(local_dir) / filename).write_text("{" if filename == datasets_hub.STAMP else json.dumps({"total_episodes": 5}))
        return str(Path(local_dir) / filename)

    monkeypatch.setattr(datasets_hub, "hf_hub_download", download)
    monkeypatch.setattr(datasets_hub, "upload_file", lambda **kwargs: pytest.fail("uploaded over the Hub's stamp"))
    with pytest.raises(RuntimeError, match="cannot be read.*nothing was deleted"):
        datasets_hub.free("cube", tmp_path)
    assert (tmp_path / "cube").is_dir()


def test_is_pushed_when_the_counts_match(tmp_path, monkeypatch):
    write_info(tmp_path / "cube", 5)
    hub_has(monkeypatch, 5)
    assert datasets_hub.is_pushed("cube", tmp_path) is True


@pytest.mark.parametrize("hub", [None, 4])
def test_is_pushed_is_false_when_the_hub_cannot_confirm(tmp_path, monkeypatch, hub):
    write_info(tmp_path / "cube", 5)
    hub_has(monkeypatch, hub)  # unreachable, or fewer episodes
    assert datasets_hub.is_pushed("cube", tmp_path) is False


def test_is_pushed_is_false_without_a_repository_or_a_local_copy(tmp_path, monkeypatch):
    def missing(**kwargs):
        raise not_found()

    monkeypatch.setattr(datasets_hub, "hf_hub_download", missing)
    write_info(tmp_path / "cube", 5)
    assert datasets_hub.is_pushed("cube", tmp_path) is False
    (tmp_path / "cube/meta/info.json").write_text("not json")
    assert datasets_hub.is_pushed("cube", tmp_path) is False
    assert datasets_hub.is_pushed("absent", tmp_path) is False


@pytest.mark.parametrize("name", ["..", ".", "a/b", "", "-x", "a b", "../up"])
def test_a_bad_name_is_refused_before_anything_happens(tmp_path, monkeypatch, name):
    root = tmp_path / "datasets"
    root.mkdir()
    (tmp_path / "keep").mkdir()
    for function in ("snapshot_download", "hf_hub_download", "upload_file"):
        monkeypatch.setattr(datasets_hub, function, lambda *args, **kwargs: pytest.fail("the Hub was called"))
    for call in (lambda: datasets_hub.repo_id(name), lambda: datasets_hub.ensure_local(name, root), lambda: datasets_hub.free(name, root),
                 lambda: datasets_hub.upload_stamp(name, root)):
        with pytest.raises(ValueError, match="dataset name"):
            call()
    assert datasets_hub.is_pushed(name, root) is False  # never raises
    assert sorted(path.name for path in tmp_path.iterdir()) == ["datasets", "keep"] and not list(root.iterdir())


def test_missing_account_is_explained(monkeypatch):
    monkeypatch.delenv("HF_USER")
    with pytest.raises(RuntimeError, match="Set HF_USER in local.env."):
        datasets_hub.repo_id("cube")


def test_the_stamp_is_uploaded_to_the_dataset_repository(tmp_path, monkeypatch):
    stamp_dataset(tmp_path / "cube", "aaaaaaaa")
    sent = {}
    monkeypatch.setattr(datasets_hub, "upload_file", lambda **kwargs: sent.update(kwargs))
    datasets_hub.upload_stamp("cube", tmp_path)
    assert sent == {"path_or_fileobj": tmp_path / "cube/meta/elbo_calibration.json", "path_in_repo": "meta/elbo_calibration.json",
                    "repo_id": "someone/cube", "repo_type": "dataset"}


def test_stamp_is_written_once(tmp_path):
    stamp_dataset(tmp_path, "aaaaaaaa")
    stamp_dataset(tmp_path, "bbbbbbbb")
    assert dataset_calibration(tmp_path) == "aaaaaaaa"


def test_a_dataset_without_a_readable_stamp_has_no_calibration(tmp_path):
    assert dataset_calibration(tmp_path) is None
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta/elbo_calibration.json").write_text("{")
    assert dataset_calibration(tmp_path) is None


def test_a_download_that_never_finishes_leaves_no_dataset_behind(tmp_path, monkeypatch):
    """The service stops in the middle of a download: no exception reaches the downloading thread."""
    written, release = threading.Event(), threading.Event()

    def stuck(repo, repo_type, local_dir):
        write_info(Path(local_dir), 3)
        written.set()
        release.wait(10)
        raise SystemExit

    monkeypatch.setattr(datasets_hub, "snapshot_download", stuck)
    def download():
        with pytest.raises(SystemExit):
            datasets_hub.ensure_local("cube", tmp_path)

    thread = threading.Thread(target=download, daemon=True)
    thread.start()
    try:
        assert written.wait(5)
        assert not (tmp_path / "cube").exists() and not list(tmp_path.glob("*/meta/info.json"))
    finally:
        release.set()
        thread.join(5)


def test_a_finished_download_is_moved_into_place_and_a_stale_staging_folder_is_removed(tmp_path, monkeypatch):
    (tmp_path / ".partial/cube").mkdir(parents=True)
    (tmp_path / ".partial/cube/stale").write_text("x")

    def download(repo, repo_type, local_dir):
        assert not (Path(local_dir) / "stale").exists() and Path(local_dir).parent.name == ".partial"
        write_info(Path(local_dir), 3)

    monkeypatch.setattr(datasets_hub, "snapshot_download", download)
    assert datasets_hub.ensure_local("cube", tmp_path)
    assert (tmp_path / "cube/meta/info.json").is_file() and not (tmp_path / ".partial/cube").exists()


def test_the_download_callback_runs_only_when_there_is_something_to_download(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(datasets_hub, "repo_exists", lambda repo, repo_type: False)
    monkeypatch.setattr(datasets_hub, "snapshot_download", lambda *args, **kwargs: pytest.fail("downloaded"))
    assert datasets_hub.ensure_local("nope", tmp_path, on_download=lambda: calls.append(1)) is False and calls == []
    monkeypatch.setattr(datasets_hub, "repo_exists", lambda repo, repo_type: True)
    monkeypatch.setattr(datasets_hub, "snapshot_download", lambda repo, repo_type, local_dir: write_info(Path(local_dir), 1))
    assert datasets_hub.ensure_local("cube", tmp_path, on_download=lambda: calls.append(1)) and calls == [1]


def test_the_stamp_is_read_from_the_hub_fresh(monkeypatch):
    def fake_download(repo_id, filename, repo_type, local_dir, force_download):
        assert (repo_id, filename, repo_type) == ("someone/cube", "meta/elbo_calibration.json", "dataset") and force_download
        stamp_dataset(Path(local_dir), "aaaaaaaa")
        return str(Path(local_dir) / filename)

    monkeypatch.setattr(datasets_hub, "hf_hub_download", fake_download)
    assert datasets_hub.hub_calibration("cube") == "aaaaaaaa"


@pytest.mark.parametrize("failure", [OSError("no network"), not_found()])
def test_a_hub_stamp_that_cannot_be_read_is_none(monkeypatch, failure):
    def broken(**kwargs):
        raise failure

    monkeypatch.setattr(datasets_hub, "hf_hub_download", broken)
    assert datasets_hub.hub_calibration("cube") is None


def test_a_hub_stamp_needs_an_account_and_a_good_name_and_never_raises(monkeypatch):
    monkeypatch.setattr(datasets_hub, "hf_hub_download", lambda **kwargs: pytest.fail("the Hub was called"))
    assert datasets_hub.hub_calibration("../up") is None
    monkeypatch.delenv("HF_USER")
    assert datasets_hub.hub_calibration("cube") is None


def test_a_damaged_hub_stamp_is_none(monkeypatch):
    def fake_download(repo_id, filename, repo_type, local_dir, force_download):
        (Path(local_dir) / "meta").mkdir(parents=True)
        (Path(local_dir) / filename).write_text("{")
        return str(Path(local_dir) / filename)

    monkeypatch.setattr(datasets_hub, "hf_hub_download", fake_download)
    assert datasets_hub.hub_calibration("cube") is None


def test_a_new_recording_under_a_name_the_hub_has_is_refused(monkeypatch):
    """LeRobot would upload the new episodes over the Hub's (after free-space, nothing here says the dataset exists)."""
    monkeypatch.setenv("PIXI_ENVIRONMENT_NAME", "default")
    with pytest.raises(RuntimeError) as refusal:
        datasets_hub.check_new("cube", "false")
    assert "someone/cube is already on Hugging Face" in str(refusal.value) and "press Record in Foxglove" in str(refusal.value)
    # commands that work as typed: inside pixi, with the real repository, and record's positional arguments (resume is the 4th)
    assert ("`pixi run -e default hf download someone/cube --repo-type dataset --local-dir datasets/cube`, "
            'then `pixi run -e default record "<task>" cube <episodes> true`') in str(refusal.value)


def test_a_new_recording_under_a_new_name_and_a_continued_one_go_ahead(monkeypatch):
    datasets_hub.check_new("cube", "true")  # continuing: the Hub is not asked
    monkeypatch.setattr(datasets_hub, "repo_exists", lambda repo, repo_type: False)
    datasets_hub.check_new("cube", "false")


def test_a_new_recording_is_refused_when_the_hub_cannot_be_reached(monkeypatch):
    def offline(repo, repo_type):
        raise OSError("no network")

    monkeypatch.setattr(datasets_hub, "repo_exists", offline)
    with pytest.raises(RuntimeError, match="could not be reached.*nothing was recorded.*no network"):
        datasets_hub.check_new("cube", "false")
