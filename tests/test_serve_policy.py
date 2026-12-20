"""The laptop's policy server: the filled configuration, the command and the request to paste. No model, no network."""

import json
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import serve_policy  # noqa: E402

CHECKPOINT = Path("/work/outputs/train/act_pi_first/checkpoints/last/pretrained_model")
JOINTS = ["joint_1.pos", "joint_2.pos", "joint_3.pos", "joint_4.pos", "joint_5.pos", "joint_6.pos", "gripper.pos"]


def test_act_is_served_with_the_wrist_camera():
    config = yaml.safe_load(serve_policy.fill("pi_first", "act", CHECKPOINT))
    assert config["deployment"] == "act_pi_first" and config["model"] == {"repo_or_path": str(CHECKPOINT), "device": "cuda"}
    assert config["semantics"] == "elbo-follower-degrees-v1" and config["robot_type"] == "elbo_follower"
    assert config["execution"] == {"action_fps": 30}
    state, camera = config["features"]
    assert state["name"] == "observation.state" and state["names"] == JOINTS and state["shape"] == [7]
    assert camera["name"] == "observation.images.wrist" and camera["shape"] == [480, 640, 3] and camera["kind"] == "rgb"
    assert config["action_feature"]["names"] == JOINTS and config["action_feature"]["shape"] == [7]
    assert {feature["semantics"] for feature in [*config["features"], config["action_feature"]]} == {"elbo-follower-degrees-v1"}


def test_smolvla_sees_the_wrist_camera_as_camera1():
    config = yaml.safe_load(serve_policy.fill("pi_first", "smolvla", CHECKPOINT))
    assert config["deployment"] == "smolvla_pi_first" and config["features"][1]["name"] == "observation.images.camera1"


def test_diffusion_and_unknown_policies_are_refused():
    with pytest.raises(ValueError, match="Diffusion cannot run through the policy server. Use act or smolvla."):
        serve_policy.fill("pi_first", "diffusion", CHECKPOINT)
    with pytest.raises(ValueError, match="Use act or smolvla"):
        serve_policy.fill("pi_first", "pi0", CHECKPOINT)


@pytest.mark.parametrize("name", ["", "a/b", "../up", "a b", "-x"])
def test_a_bad_name_is_refused(name):
    with pytest.raises(ValueError, match="name"):
        serve_policy.fill(name, "act", CHECKPOINT)


def test_a_checkpoint_path_with_odd_characters_stays_one_string():
    path = Path("/work/my outputs: 'x'/pretrained_model")
    assert yaml.safe_load(serve_policy.fill("pi_first", "act", path))["model"]["repo_or_path"] == str(path)


def test_the_server_listens_on_the_given_address_only():
    assert serve_policy.server_command(Path("/work/outputs/serve/act_pi_first.yaml"), "100.64.0.9") == [
        "lerobot-policy-server", "--config_path=/work/outputs/serve/act_pi_first.yaml", "--zenoh.listen_endpoints=[tcp/100.64.0.9:7447]"]


def test_the_request_to_paste_names_the_server():
    assert json.loads(serve_policy.request("pi_first", "act", "100.64.0.9")) == {"name": "pi_first", "policy": "act", "server": "100.64.0.9"}


def test_the_joint_names_are_the_followers():
    elbo = pytest.importorskip("lerobot_robot_elbo")  # the arm plugin is not in the desk environment
    assert [f"{motor}.pos" for motor in elbo.MOTOR_IDS] == JOINTS


def test_the_filled_file_is_a_server_configuration(tmp_path):
    """LeRobot reads it as `lerobot-policy-server --config_path` does; reading it loads no model."""
    import draccus
    from lerobot.remote_inference.configs import ServerConfig

    path = tmp_path / "act_pi_first.yaml"
    path.write_text(serve_policy.fill("pi_first", "act", CHECKPOINT))
    config = draccus.parse(config_class=ServerConfig, config_path=str(path), args=serve_policy.server_command(path, "100.64.0.9")[2:])
    assert config.deployment == "act_pi_first" and config.zenoh.listen_endpoints == ["tcp/100.64.0.9:7447"]
    assert config.features[1].shape == (480, 640, 3) and config.action_feature.names == tuple(JOINTS)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_a_missing_checkpoint_is_refused_before_the_network_is_asked(workspace, monkeypatch):
    monkeypatch.setattr(serve_policy.subprocess, "run", lambda *args, **kwargs: pytest.fail("asked Tailscale"))
    monkeypatch.setattr(serve_policy.os, "execvp", lambda *args: pytest.fail("started the server"))
    with pytest.raises(SystemExit, match="pixi run -e desk train pi_first act"):
        serve_policy.main(["pi_first", "act", "last"])


def test_main_writes_the_file_prints_the_request_and_starts_the_server(workspace, monkeypatch, capsys):
    folder = workspace / "outputs/train/act_pi_first/checkpoints/last/pretrained_model"
    folder.mkdir(parents=True)
    monkeypatch.setattr(serve_policy.subprocess, "run", lambda argv, **kwargs: type("Done", (), {"stdout": "100.64.0.9\n"})())
    started = []
    monkeypatch.setattr(serve_policy.os, "execvp", lambda program, argv: started.append(argv))
    serve_policy.main(["pi_first", "act", "last"])
    config = workspace / "outputs/serve/act_pi_first.yaml"
    assert yaml.safe_load(config.read_text())["model"]["repo_or_path"] == str(folder)
    assert started == [serve_policy.server_command(config, "100.64.0.9")]
    assert '{"name": "pi_first", "policy": "act", "server": "100.64.0.9"}' in capsys.readouterr().out


def test_without_tailscale_the_server_does_not_start(workspace, monkeypatch):
    (workspace / "outputs/train/act_pi_first/checkpoints/last/pretrained_model").mkdir(parents=True)

    def no_tailscale(*args, **kwargs):
        raise FileNotFoundError("tailscale")

    monkeypatch.setattr(serve_policy.subprocess, "run", no_tailscale)
    monkeypatch.setattr(serve_policy.os, "execvp", lambda *args: pytest.fail("started the server"))
    with pytest.raises(SystemExit, match="Tailscale"):
        serve_policy.main(["pi_first", "act", "last"])
