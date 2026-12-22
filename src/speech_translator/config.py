"""The user's settings, saved in ~/.config/speech-translator/settings.json. No speech or text is saved here."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path

log = logging.getLogger(__name__)

CHOICES = {"source": ("both", "mic", "computer"), "language": ("detect", "bn", "en")}


def settings_file() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    return Path(base) / "speech-translator" / "settings.json"


@dataclass
class Settings:
    source: str = "both"  # "mic", "computer" or "both"
    language: str = "detect"  # "bn", "en" or "detect"
    translate: bool = False  # show and make translations
    mic_id: str = ""  # empty: the system default
    mic_name: str = ""
    speaker_id: str = ""
    speaker_name: str = ""
    keep_on_top: bool = False
    width: int = 960
    height: int = 600
    save_folder: str = ""

    @classmethod
    def load(cls) -> Settings:
        """The saved settings. Anything missing or damaged gets its default."""
        settings = cls()
        try:
            saved = json.loads(settings_file().read_text(encoding="utf-8"))
        except FileNotFoundError:
            return settings
        except (OSError, ValueError):
            log.warning("the settings file could not be read, so the defaults are used")
            return settings
        if isinstance(saved, dict):
            for field in fields(cls):
                value = saved.get(field.name)
                if type(value) is type(field.default) and value in CHOICES.get(field.name, (value,)):
                    setattr(settings, field.name, value)
        return settings

    def save(self) -> None:
        path = settings_file()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            new = path.with_suffix(".new")
            new.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            new.replace(path)  # all or nothing, so a crash cannot leave half a file
        except OSError:
            log.warning("the settings could not be saved")
