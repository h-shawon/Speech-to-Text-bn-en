"""Add the app to the desktop menu, or take it out again. Only for this user, so no sudo is needed.

  uv run python scripts/menu_shortcut.py           # add it, or update it after moving the project folder
  uv run python scripts/menu_shortcut.py --remove
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent


def shortcut_file() -> Path:
    base = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share"
    return Path(base) / "applications" / "speech-translator.desktop"  # the name set in __main__.py


def value(text: str) -> str:
    return text.replace("\\", "\\\\")


def argument(text: str) -> str:
    """One quoted part of the Exec line."""
    for character in '\\"`$':
        text = text.replace(character, "\\" + character)
    return value(f'"{text}"').replace("%", "%%")


def shortcut(project: Path) -> str:
    # Python is started directly, because `uv run` may try to go online.
    python = project / ".venv" / "bin" / "python"
    icon = project / "src" / "speech_translator" / "icon.svg"
    return f"""[Desktop Entry]
Type=Application
Name=Speech translator
Comment=Turn Bengali and English speech into text, and translate it
Exec={argument(str(python))} -m speech_translator
TryExec={value(str(python))}
Path={value(str(project))}
Icon={value(str(icon))}
Terminal=false
Categories=AudioVideo;Audio;
Keywords=Bengali;Bangla;transcribe;meeting;microphone;
StartupWMClass=speech-translator
"""


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--remove", action="store_true", help="take the app out of the menu")
    args = p.parse_args()
    path = shortcut_file()
    if args.remove:
        path.unlink(missing_ok=True)
        print("The app is no longer in the menu.")
        return 0
    if not (PROJECT / ".venv" / "bin" / "python").exists():
        print("Run `uv sync` first.")
        return 1
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(shortcut(PROJECT), encoding="utf-8")
    print('Added. Look for "Speech translator" in the menu.')
    return 0


if __name__ == "__main__":
    sys.exit(main())
