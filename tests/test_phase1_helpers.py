"""Unit tests for the pure helpers in scripts/try_speech.py (no models or audio needed)."""

from prepare_models import file_digest
from try_speech import choose_language, split_sentences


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


def test_choose_language_ignores_other_languages():
    lang, bn, en = choose_language([("hi", 0.6), ("bn", 0.25), ("en", 0.1)])
    assert (lang, bn, en) == ("bn", 0.25, 0.1)


def test_choose_language_english_and_missing_scores():
    assert choose_language([("en", 0.9)])[0] == "en"


def test_file_digest_matches_known_hashes(tmp_path):
    f = tmp_path / "x"
    f.write_bytes(b"hello\n")
    assert file_digest(f, "git") == "ce013625030ba8dba906f756967f9e9ca394464a"  # git hash-object
    assert file_digest(f, "sha256") == "5891b5b522d5df086d0ff0b110fbd9d21bb4fc7163af34d08286a2e846f6be03"
