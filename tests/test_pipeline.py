"""Queues, order, stopping and failures, with made-up models and recorders."""

import threading

import numpy as np
import pytest

from speech_translator import pipeline as module
from speech_translator.models import ModelProblem
from speech_translator.pipeline import Failed, Finished, Line, Pipeline, Ready, Waiting
from speech_translator.segmenter import Segment
from speech_translator.transcriber import Transcript, Word


def segment(name, label="You", seconds=5.0, **options):
    """A piece of speech. The made-up speech model finds its text by the first sample."""
    number = len(SAID)
    SAID.append(name)
    return Segment(label, np.full(int(seconds * 16000), number, dtype=np.float32), 0.0, seconds, **options)


SAID: list[str] = []


class FakeSpeech:
    note = None
    scores = {}
    unsure = ()

    def __init__(self):
        self.gate = threading.Event()
        self.gate.set()
        self.used, self.timed = [], 0

    def detect(self, audio):
        return self.scores.get(SAID[int(audio[0])], (0.0, 1.0))

    def transcribe(self, audio, language):
        self.gate.wait(5)
        text = SAID[int(audio[0])]
        self.used.append((text, language))
        if text == "crash":
            raise RuntimeError("out of memory")
        return Transcript(language, f"wrong {text}" if (text, language) in self.unsure else text,
                          confidence=-1.5 if (text, language) in self.unsure else -0.1)

    def time_words(self, audio, transcript):
        self.timed += 1
        return [Word(w, i, i + 1) for i, w in enumerate(transcript.text.split())]


class FakeTranslator:
    def translate(self, text, source):
        if text == "bad":
            raise RuntimeError("oops")
        return f"{source}:{text}"


@pytest.fixture
def make():
    made = []

    def build(speech=None, translation=FakeTranslator, language="en"):
        speech = speech or FakeSpeech()
        events = []
        p = Pipeline(events.append, language, load_speech=speech if callable(speech) else lambda: speech,
                     load_translation=translation)
        made.append(p)
        p.start()
        return p, events, speech

    SAID.clear()
    yield build
    for p in made:
        p.close(timeout=5)
        assert not any(t.is_alive() for t in p._threads)


def lines(events):
    return [e for e in events if isinstance(e, Line)]


def finish(p):
    p.stop()
    assert p.wait(5)


def missing():
    raise ModelProblem("Translation model missing")


def test_text_comes_first_then_the_translation_in_order(make):
    p, events, _ = make()
    for i in range(20):
        p.submit(segment(f"s{i}", "You" if i % 2 else "Others"))
    finish(p)
    got = lines(events)
    first = [e for e in got if e.translation is None]
    second = [e for e in got if e.translation]
    assert [e.text for e in first] == [f"s{i}" for i in range(20)]
    assert [e.translation for e in second] == [f"en:s{i}" for i in range(20)]
    assert [e.id for e in first] == [e.id for e in second] == list(range(1, 21))
    assert [e.label for e in first[:2]] == ["Others", "You"]
    assert all(got.index(a) < got.index(b) for a, b in zip(first, second))


def test_stop_returns_at_once_and_finishes_the_queue(make):
    p, events, speech = make()
    speech.gate.clear()
    for i in range(5):
        p.submit(segment(f"s{i}"))
    p.stop()
    assert not p.wait(0.1) and Finished() not in events
    assert Waiting(5) in events  # falling behind is reported
    speech.gate.set()
    assert p.wait(5)
    assert len([e for e in lines(events) if e.translation]) == 5
    assert [e for e in events if isinstance(e, Waiting)][-1] == Waiting(0)
    assert events[-1] == Finished()


def test_stopping_the_recorders_keeps_speech_in_progress(make, monkeypatch):
    class FakeRecorder:
        def __init__(self, label, device, on_segment):
            self.label, self.on_segment = label, on_segment

        def start(self):
            pass

        def stop(self):
            self.on_segment(segment(f"last from {self.label}", self.label))

    monkeypatch.setattr(module, "Recorder", FakeRecorder)
    p, events, _ = make()
    for _ in range(2):  # it can be used again after stopping
        p.listen({"You": None, "Others": None})
        with pytest.raises(RuntimeError):
            p.listen({"You": None})
        finish(p)
    texts = [e.translation for e in lines(events) if e.translation]
    assert texts == ["en:last from You", "en:last from Others"] * 2
    assert events.count(Finished()) == 2


def test_a_missing_translation_model_does_not_stop_transcription(make):
    p, events, _ = make(translation=missing)
    p.submit(segment("one"))
    p.submit(segment("two"))
    finish(p)
    assert Failed("translation", "Translation model missing") in events
    assert [e.text for e in lines(events) if not e.problem] == ["one", "two"]
    assert [e.text for e in lines(events) if e.problem] == ["one", "two"]


def test_retry_translates_the_lines_that_missed_out(make):
    available = threading.Event()
    p, events, _ = make(translation=lambda: FakeTranslator() if available.is_set() else missing())
    p.submit(segment("one"))
    finish(p)
    available.set()
    p.retry_translation()
    p.submit(segment("two"))
    finish(p)
    assert Ready("translation") in events
    assert [(e.id, e.translation, e.problem) for e in lines(events) if e.translation] == [
        (1, "en:one", None), (2, "en:two", None)]


def test_nothing_is_loaded_or_translated_while_translation_is_off(make):
    loaded = []
    p = Pipeline(events := [].append, "en", FakeSpeech, lambda: loaded.append(1) or FakeTranslator(), translate=False)
    got = events.__self__
    p.start()
    for name in ("one", "two", "three"):
        p.submit(segment(name))
    finish(p)
    assert not loaded and [e.text for e in lines(got)] == ["one", "two", "three"] and Waiting(0) in got
    p.forget_up_to = 1  # cleared by the user
    p.set_translate(True)
    p.submit(segment("four"))
    finish(p)
    assert [e.translation for e in lines(got) if e.translation] == ["en:two", "en:three", "en:four"]
    assert loaded == [1]
    assert p.close(timeout=5)


def test_closing_does_not_wait_for_old_lines_to_be_translated(make):
    begun, go, done = threading.Event(), threading.Event(), []

    class Slow:
        def translate(self, text, source):
            begun.set()
            go.wait(5)
            done.append(text)
            return text

    p = Pipeline(lambda e: None, "en", FakeSpeech, Slow, translate=False)
    p.start()
    for i in range(20):
        p.submit(segment(f"s{i}"))
    finish(p)
    p.set_translate(True)
    assert begun.wait(5)
    p._skip.set()
    go.set()
    assert p.close(timeout=5, finish=False) and done == ["s0"]


def test_one_failure_does_not_stop_the_rest(make):
    p, events, _ = make()
    for name in ("crash", "bad", "good", ""):
        p.submit(segment(name))
    finish(p)
    last = {e.id: e for e in lines(events)}
    assert "written down" in last[1].problem
    assert last[2].text == "bad" and "Not translated" in last[2].problem
    assert last[3].translation == "en:good"
    assert last[4].text == "" and last[4].problem is None  # no words: reported, not hidden


def test_a_missing_speech_model_is_reported_and_stop_still_works(make):
    def no_speech():
        raise ModelProblem("Speech model missing")

    p, events, _ = make(speech=no_speech)
    p.submit(segment("one"))
    finish(p)
    assert Failed("speech", "Speech model missing") in events
    assert lines(events)[0].problem


def test_automatic_language_remembers_each_source_separately(make):
    speech = FakeSpeech()
    speech.scores = {"bn clear": (0.9, 0.0), "close": (0.45, 0.5)}
    p, _, _ = make(speech, language="detect")
    p.submit(segment("bn clear", "Others"))
    p.submit(segment("en clear", "You"))
    p.submit(segment("close", "Others"))
    p.submit(segment("close", "You"))
    finish(p)
    assert [language for _, language in speech.used] == ["bn", "en", "bn", "en"]


def test_a_short_bengali_piece_is_not_written_by_the_english_model(make):
    speech = FakeSpeech()
    speech.scores = {"ধন্যবাদ": (0.01, 0.4)}  # the detector is wrong about short pieces
    speech.unsure = {("ধন্যবাদ", "en"), ("thank you", "bn")}
    p, events, _ = make(speech, language="detect")
    p.submit(segment("ধন্যবাদ", seconds=0.8))
    p.submit(segment("thank you", seconds=0.8))
    finish(p)
    assert [e.translation for e in lines(events) if e.translation] == ["bn:ধন্যবাদ।", "en:thank you"]


def test_a_long_bengali_piece_taken_for_english_gets_a_second_opinion(make):
    speech = FakeSpeech()
    speech.scores = {"ক্রেজেল এবং গাইড": (0.05, 0.33), "Hohen Jeff": (0.0, 0.9)}  # scores seen with real speech
    speech.unsure = {("ক্রেজেল এবং গাইড", "en")}
    p, events, _ = make(speech, language="detect")
    p.submit(segment("ক্রেজেল এবং গাইড", seconds=9.4))
    p.submit(segment("Hohen Jeff", seconds=9.4))
    finish(p)
    assert [e.translation for e in lines(events) if e.translation] == ["bn:ক্রেজেল এবং গাইড।", "en:Hohen Jeff"]
    assert speech.used[-1] == ("Hohen Jeff", "en")  # sure enough, so the second model is not used


def test_bengali_gets_breaks_from_pauses_before_translation(make):
    p, events, speech = make(language="bn")
    text = "কাজটা ভালোভাবে চলছে রহিম সাহেব অফিসে"
    p.submit(segment(text, pauses=((2.8, 3.2),)))
    p.submit(segment(text))  # no pauses, so there is nothing to time
    p.submit(segment("আমরা কাল", at_pause=False))
    finish(p)
    assert [e.translation for e in lines(events) if e.translation] == [
        "bn:কাজটা ভালোভাবে চলছে। রহিম সাহেব অফিসে।", f"bn:{text}।", "bn:আমরা কাল"]
    assert speech.timed == 1


def test_missing_word_times_still_give_text(make):
    speech = FakeSpeech()
    speech.time_words = lambda audio, transcript: None
    p, events, _ = make(speech, language="bn")
    p.submit(segment("কাজটা হয়েছে এখন আমরা যাব", pauses=((1.0, 1.4),)))
    finish(p)
    assert lines(events)[0].text == "কাজটা হয়েছে। এখন আমরা যাব।"


def test_a_fault_in_the_display_does_not_stop_the_work():
    done = []

    def broken(event):
        done.append(event)
        raise ValueError

    p = Pipeline(broken, "en", load_speech=FakeSpeech, load_translation=FakeTranslator)
    p.start()
    SAID.clear()
    p.submit(segment("one"))
    p.close(timeout=5)
    assert Finished() in done
