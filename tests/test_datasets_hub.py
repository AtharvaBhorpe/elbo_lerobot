"""Datasets and Hugging Face: pulling, checking and freeing. Every Hub function is replaced; nothing here touches the network."""

import json
import sys
from pathlib import Path

import httpx
import pytest
from huggingface_hub.errors import RepositoryNotFoundError

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import datasets_hub  # noqa: E402
from robot_state import dataset_calibration, stamp_dataset  # noqa: E402


@pytest.fixture(autouse=True)
def account(monkeypatch):
    monkeypatch.setenv("HF_USER", "someone")


def not_found() -> RepositoryNotFoundError:
    return RepositoryNotFoundError("no such repository", response=httpx.Response(404, request=httpx.Request("GET", "https://huggingface.co/x")))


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
