"""The desktop menu shortcut."""

import shutil
import subprocess
import sys
from pathlib import Path

import menu_shortcut
import pytest


def test_added_and_removed(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["menu_shortcut.py"])
    assert menu_shortcut.main() == 0
    text = menu_shortcut.shortcut_file().read_text(encoding="utf-8")
    icon = next(line for line in text.splitlines() if line.startswith("Icon=")).removeprefix("Icon=")
    assert Path(icon).is_file()
    monkeypatch.setattr(sys, "argv", ["menu_shortcut.py", "--remove"])
    assert menu_shortcut.main() == 0
    assert not menu_shortcut.shortcut_file().exists()


@pytest.mark.parametrize("folder", ["Speech to text", 'a "b" $HOME `c` 100% \\d', "কথা"])
def test_the_desktop_accepts_any_folder_name(tmp_path, folder):
    text = menu_shortcut.shortcut(tmp_path / folder)
    checker = shutil.which("desktop-file-validate")
    if not checker:
        pytest.skip("desktop-file-validate is not installed")
    file = tmp_path / "x.desktop"
    file.write_text(text, encoding="utf-8")
    result = subprocess.run([checker, str(file)], capture_output=True, text=True)
    assert result.returncode == 0 and "error" not in result.stdout, result.stdout


def test_awkward_characters_are_escaped():
    assert menu_shortcut.argument("/a b/100%/$x") == '"/a b/100%%/\\\\$x"'
