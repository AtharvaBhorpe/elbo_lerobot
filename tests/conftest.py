import sys
from pathlib import Path

import pytest


@pytest.fixture
def ui(monkeypatch):
    """scripts/ui.py imported with the port variables set; skipped where the arm plugin is not installed."""
    pytest.importorskip("lerobot_robot_elbo")
    monkeypatch.setenv("ELBO_FOLLOWER_PORT", "/dev/null")
    monkeypatch.setenv("ELBO_LEADER_PORT", "/dev/null")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import ui

    return ui
