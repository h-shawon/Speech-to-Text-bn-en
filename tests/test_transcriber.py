"""Language choice and word times, with a made-up speech model."""

from types import SimpleNamespace

import numpy as np
import pytest

from speech_translator.transcriber import Transcriber, Transcript, Word, choose_language, choose_short_language, join_words


@pytest.mark.parametrize(("bn", "en", "previous", "expected"), [
    (0.25, 0.1, None, "bn"),
    (0.0, 0.9, None, "en"),
    (0.9, 0.05, "en", "bn"),  # a clear score wins over the previous language
    (0.05, 0.9, "bn", "en"),
    (0.45, 0.4, "en", "en"),  # close scores keep the previous language
    (0.4, 0.45, "bn", "bn"),
    (0.4, 0.45, None, "en"),  # with no previous one, the higher score wins
    (0.0, 0.0, "en", "en"),
])
def test_choose_language(bn, en, previous, expected):
    assert choose_language(bn, en, previous) == expected


@pytest.mark.parametrize(("bn", "en", "bengali", "english", "previous", "expected"), [
    (0.01, 0.4, ("ধন্যবাদ", -0.1), ("I don't know but", -1.2), None, "bn"),  # the fault found in the hand test
    (0.01, 0.4, ("ধন্যবাদ", -0.1), ("I don't know but", -1.2), "en", "bn"),
    (0.0, 0.9, ("থ্যাংক ইউ", -0.3), ("Thank you.", -0.2), "bn", "en"),
    (0.01, 0.4, ("ওকে", -0.3), ("Okay.", -0.3), "bn", "bn"),  # too close: keep the previous language
    (0.01, 0.4, ("ওকে", -0.3), ("Okay.", -0.3), "en", "en"),
    (0.01, 0.4, ("ধন্যবাদ", -0.1), ("", 0.0), None, "bn"),  # writing nothing is not a sign of being sure
    (0.0, 0.9, ("", 0.0), ("Yes.", -0.5), None, "en"),
])
def test_short_pieces_go_to_the_model_that_is_surer(bn, en, bengali, english, previous, expected):
    bengali, english = Transcript("bn", bengali[0], (), bengali[1]), Transcript("en", english[0], (), english[1])
    assert choose_short_language(bn, en, bengali, english, previous) == expected


class FakeWhisper:
    def __init__(self, texts=(" আমি  ভালো ", "আছি ")):
        self.texts, self.options = texts, None

    def transcribe(self, audio, **options):
        self.options = options
        return (SimpleNamespace(text=t, tokens=[i], avg_logprob=-0.5) for i, t in enumerate(self.texts)), None

    def detect_language(self, audio):
        return "hi", 0.6, [("hi", 0.6), ("bn", 0.25), ("en", 0.1)]


def fake(**models):
    t = Transcriber.__new__(Transcriber)
    t.models = models
    return t


AUDIO = np.zeros(16000, dtype=np.float32)


def test_detect_ignores_other_languages():
    assert fake(en=FakeWhisper()).detect(AUDIO) == (0.25, 0.1)


def test_transcribe_uses_the_agreed_settings():
    model = FakeWhisper()
    result = fake(bn=model).transcribe(AUDIO, "bn")
    assert result == Transcript("bn", "আমি ভালো আছি", (0, 1), -0.5)
    assert model.options["language"] == "bn" and model.options["condition_on_previous_text"] is False
    assert "word_timestamps" not in model.options  # it makes the Bengali model invent text


def test_word_times_that_fail_give_none():
    assert fake(bn=object()).time_words(AUDIO, Transcript("bn", "আমি", (1,))) is None


def test_punctuation_is_joined_to_the_word_before():
    timed = [(" আমি", 0.0, 0.5), (" যাই", 0.5, 1.0), ("।", 1.0, 1.4), (" তুমি", 1.4, 2.0), ("", 2.0, 2.0)]
    assert join_words(timed) == [Word("আমি", 0.0, 0.5), Word("যাই।", 0.5, 1.0), Word("তুমি", 1.4, 2.0)]
