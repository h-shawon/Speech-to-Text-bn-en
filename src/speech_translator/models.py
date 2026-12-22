"""Where the models are, and the error for one that is missing or cannot be used."""

from pathlib import Path

MODELS = Path(__file__).resolve().parents[2] / "models"
SPEECH_MODELS = {
    "bn": MODELS / "speech" / "bangla-asr-whisper-medium-ct2",
    "en": MODELS / "speech" / "whisper-small",  # also detects the language
}
TRANSLATION_MODELS = {
    "bn": MODELS / "translation" / "banglat5_nmt_bn_en-ct2",  # Bengali -> English
    "en": MODELS / "translation" / "banglat5_nmt_en_bn-ct2",  # English -> Bengali
}


class ModelProblem(Exception):
    """A model cannot be used. The message is in plain words."""
