import json

import pytest

from speech_translator.config import Settings, settings_file


def test_settings_are_remembered():
    Settings(source="mic", mic_id="m1", mic_name="মাইক", keep_on_top=True).save()
    assert Settings.load() == Settings(source="mic", mic_id="m1", mic_name="মাইক", keep_on_top=True)


def test_the_first_run_uses_the_defaults():
    assert Settings.load() == Settings()


@pytest.mark.parametrize("text", ["", "{half", "[1, 2]", "\x00"])
def test_a_damaged_file_gives_the_defaults(text):
    settings_file().parent.mkdir(parents=True)
    settings_file().write_text(text)
    assert Settings.load() == Settings()


def test_only_wrong_values_are_replaced():
    settings_file().parent.mkdir(parents=True)
    settings_file().write_text(json.dumps({"source": "phone", "language": "bn", "width": "wide", "new": 1}))
    assert Settings.load() == Settings(language="bn")


def test_an_unwritable_place_is_not_an_error(monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", "/dev/null")
    Settings().save()
