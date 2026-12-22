import os

import pytest

os.environ["QT_QPA_PLATFORM"] = "offscreen"  # window tests must not open real windows


@pytest.fixture(autouse=True)
def own_settings(tmp_path, monkeypatch):
    """Keep tests away from the user's real settings."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
