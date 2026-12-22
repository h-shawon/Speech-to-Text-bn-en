"""With the real translation model: no sentence may be lost, as happened in Phase 1. Skipped if it is missing."""

import json

import pytest

from speech_translator.models import MODELS, TRANSLATION_MODELS
from speech_translator.sentences import add_breaks, split_sentences
from test_sentences import CLIPS, joined

pytestmark = pytest.mark.skipif(not (TRANSLATION_MODELS["bn"] / "model.bin").exists(),
                                reason="the translation model is not installed")
TRANSCRIPTS = MODELS.parent / "transcripts" / "phase1.jsonl"


@pytest.fixture(scope="module")
def translator():
    from speech_translator.translator import Translator

    return Translator()


def translate(translator, text):
    """Every sentence must reach the translator and give something back."""
    seen = []
    original = translator.translate_sentences

    def watch(sentences, source):
        out = original(sentences, source)
        seen.extend(zip(sentences, out, strict=True))
        return out

    translator.translate_sentences = watch
    try:
        whole = translator.translate(text, "bn")
    finally:
        del translator.translate_sentences
    assert [s for s, _ in seen] == split_sentences(text)
    assert all(english.strip() for _, english in seen)
    return whole.lower()


@pytest.mark.parametrize("clip", CLIPS.values(), ids=CLIPS)
def test_every_sentence_is_translated(translator, clip):
    text = add_breaks(joined(clip))
    english = translate(translator, text)
    for sentence, words in clip:
        assert any(w in english for w in words), f"{sentence!r} is missing from: {english}"
    assert english.count("thank") == sum("thank" in words for _, words in clip)


# Words from every part of the three real clips that lost their endings. The clips themselves are not in git.
REAL = {
    2: ["bangladesh", "capital", "dhaka", "people", "thank"],
    3: ["third", "output", "working", "rest"],
    5: ["hope", "thank", "testing", "five"],
}


@pytest.mark.skipif(not TRANSCRIPTS.exists(), reason="the Phase 1 transcripts are only on the user's computer")
@pytest.mark.parametrize("number", REAL)
def test_the_real_clips_are_translated_in_full(translator, number):
    row = json.loads(TRANSCRIPTS.read_text(encoding="utf-8").splitlines()[number - 1])
    text = add_breaks(row["text"])
    assert text.replace("।", "") == row["text"]
    english = translate(translator, text)
    position = -1
    for word in REAL[number]:  # in this order, so the ending really is at the end
        position = english.find(word, position + 1)
        assert position >= 0, f"{word!r} is missing from: {english}"
    if number == 5:
        assert english.count("thank") == 2
