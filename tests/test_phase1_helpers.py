"""Helpers from Phase 1: text handling, checksums and choosing the graphics card (no models or audio needed)."""

import pytest

from prepare_models import file_digest
from speech_translator import transcriber
from speech_translator.models import ModelProblem
from speech_translator.sentences import bengali_full_stop, split_sentences


def test_split_bengali_danda_with_and_without_space():
    assert split_sentences("আমি ভালো আছি।তুমি কেমন আছো? ঠিক আছে!") == [
        "আমি ভালো আছি।", "তুমি কেমন আছো?", "ঠিক আছে!",
    ]


def test_split_english_keeps_decimals():
    assert split_sentences("It costs 3.5 dollars. Is that fine? Yes!") == [
        "It costs 3.5 dollars.", "Is that fine?", "Yes!",
    ]


def test_split_empty_and_unpunctuated():
    assert split_sentences("   ") == []
    assert split_sentences("no punctuation here") == ["no punctuation here"]


def test_file_digest_matches_known_hashes(tmp_path):
    f = tmp_path / "x"
    f.write_bytes(b"hello\n")
    assert file_digest(f, "git") == "ce013625030ba8dba906f756967f9e9ca394464a"  # git hash-object
    assert file_digest(f, "sha256") == "5891b5b522d5df086d0ff0b110fbd9d21bb4fc7163af34d08286a2e846f6be03"


def test_split_keeps_titles_with_the_name():
    assert split_sentences("Dr. Rahman is here. Call Md. Karim.") == ["Dr. Rahman is here.", "Call Md. Karim."]
    assert split_sentences("ড. রহমান এসেছেন। ঠিক আছে।") == ["ড. রহমান এসেছেন।", "ঠিক আছে।"]


@pytest.mark.parametrize(("before", "after"), [
    ("কলের পরে লাঞ্চ করা যাক.", "কলের পরে লাঞ্চ করা যাক।"),
    ("ঠিক আছে .", "ঠিক আছে।"),
    ('সে বলল, "আসছি."', 'সে বলল, "আসছি।"'),
    ("ঠিক আছে।", "ঠিক আছে।"),
    ("কেমন আছ?", "কেমন আছ?"),
    ("দাঁড়াও...", "দাঁড়াও..."),
    ("দাম ৩.৫ ডলার", "দাম ৩.৫ ডলার"),
    ("ড. রহমান আসবেন.", "ড. রহমান আসবেন।"),
    ("", ""),
])
def test_bengali_full_stop(before, after):
    assert bengali_full_stop(before) == after


class FakeSpeech:
    fail = False

    def __init__(self, device, compute_type, threads, languages):
        self.device, self.compute_type = device, compute_type

    def warm_up(self):
        if self.fail:
            raise RuntimeError("CUDA out of memory")


def test_auto_uses_the_card_when_it_works(monkeypatch):
    monkeypatch.setattr(transcriber, "Transcriber", FakeSpeech)
    monkeypatch.setattr(transcriber, "gpu_problem", lambda: None)
    assert transcriber.load_transcriber("auto").device == "cuda"


@pytest.mark.parametrize(("problem", "fail"), [("no card", False), (None, True)])
def test_auto_falls_back_to_the_processor(monkeypatch, problem, fail):
    monkeypatch.setattr(transcriber, "Transcriber", FakeSpeech)
    monkeypatch.setattr(FakeSpeech, "fail", fail)
    monkeypatch.setattr(transcriber, "gpu_problem", lambda: problem)
    speech = transcriber.load_transcriber("auto", "int8_float16")
    assert (speech.device, speech.compute_type) == ("cpu", "int8")
    assert "Graphics card not used" in speech.note
    with pytest.raises(ModelProblem):
        transcriber.load_transcriber("cuda")
