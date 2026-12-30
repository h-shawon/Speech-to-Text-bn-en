"""Turns speech into text, chooses between Bengali and English, and times the words."""

from __future__ import annotations

import ctypes
import importlib.util
import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .models import SPEECH_MODELS, ModelProblem

GPU_COMPUTE_TYPE = "int8_float32"  # fastest correct format measured on the GTX 1660 Ti; float16 is slow there
BENGALI_MAX_LENGTH = 880  # from the Bengali model's page: avoids cutting long transcripts
BEAM = {"bn": 1, "en": 5}  # Bengali: the model author's settings
CLOSE = 0.3  # if the less likely language has at least this share, the scores are too close to trust

# Speech that stops dead, as when Stop is pressed, can make the models repeat a word again and again.
END_SILENCE = 0.5  # seconds of silence added after each piece, which prevents nearly all of that
MOST_TOKENS = (40, 20)  # at most this many, plus this many for each second. Speech was measured at 4 to 12 a second
RUNAWAY_TOKENS = (20, 15)  # above this, the text is checked for repeats

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Word:
    text: str
    start: float  # seconds from the start of the clip
    end: float


@dataclass(frozen=True)
class Transcript:
    language: str
    text: str
    tokens: tuple[int, ...] = ()  # what the model wrote; needed to time the words
    confidence: float = 0.0  # how sure the model was: 0 is certain, lower is less sure


def join_words(timed: list[tuple[str, float, float]]) -> list[Word]:
    """Whisper times punctuation separately. A part with no space before it belongs to the word before."""
    words: list[Word] = []
    for text, start, end in timed:
        if not text.strip():
            continue
        if words and not text[0].isspace():
            last = words[-1]
            words[-1] = Word(last.text + text.strip(), last.start, last.end)
        else:
            words.append(Word(text.strip(), start, end))
    return words


def cut_repeats(text: str) -> str:
    """Cut the text after the first of three or more repeats of a word or phrase. What follows them is invented.

    Only for text that is far too long for its speech: people do say "না না না".
    """
    words = text.split()
    for start in range(len(words)):
        for size in range(1, (len(words) - start) // 3 + 1):
            phrase = words[start : start + size]
            if words[start + size : start + 3 * size] == phrase * 2:
                return " ".join(words[: start + size])
    return text


def choose_language(bn: float, en: float, previous: str | None = None) -> str:
    """Compare only the Bengali and English scores. If they are close, stay with the previous language."""
    if previous and min(bn, en) >= CLOSE * (bn + en):
        return previous
    return "bn" if bn >= en else "en"


def choose_short_language(bn: float, en: float, bengali: Transcript, english: Transcript,
                          previous: str | None = None) -> str:
    """Choose the language of a short piece that both models have written down.

    The detector often calls one to three words of Bengali English, and the English model then invents a
    sentence. So this also counts how sure each model is of its own text, and leans a little toward the
    previous language. The numbers were tuned on short clips of real Bengali and English speech.
    """
    def confidence(t: Transcript) -> float:
        return max(t.confidence, -1.0) if t.text else -1.0

    lead = confidence(bengali) - confidence(english) + 0.4 * math.log((bn + 0.001) / (en + 0.001)) + 1.4
    lead += {"bn": 0.25, "en": -0.25}.get(previous, 0.0)
    return "bn" if lead > 0 else "en"


def load_gpu_libraries() -> None:
    """Load the CUDA maths library from this project's own packages, so nothing is installed system-wide.

    The speech engine looks for libcublas.so.12 by name when it first uses the card, and finds the
    copy already loaded here. cuDNN is not needed: CTranslate2's Linux builds have it turned off.
    """
    spec = importlib.util.find_spec("nvidia")
    folders = [Path(p) / "cublas" / "lib" for p in (spec.submodule_search_locations or [])] if spec else []
    for folder in folders:
        if (folder / "libcublas.so.12").exists():
            for name in ("libcublasLt.so.12", "libcublas.so.12"):
                ctypes.CDLL(str(folder / name), mode=ctypes.RTLD_GLOBAL)
            return
    ctypes.CDLL("libcublas.so.12", mode=ctypes.RTLD_GLOBAL)  # a system copy, if there is one


def gpu_problem() -> str | None:
    """Why the graphics card cannot be used, in plain words, or None if it can."""
    import ctranslate2

    try:
        if ctranslate2.get_cuda_device_count() < 1:
            return "no NVIDIA graphics card is available"
        load_gpu_libraries()
    except (OSError, RuntimeError) as exc:
        return f"its libraries could not be loaded ({exc})"
    return None


def load_transcriber(device: str = "auto", compute_type: str | None = None, threads: int = 0,
                     languages: set[str] | None = None) -> Transcriber:
    """Load the speech models. "auto" uses the graphics card and falls back to the processor."""
    languages = languages or {"bn", "en"}
    note = None
    if device != "cpu":
        problem = gpu_problem()
        if problem is None:
            try:
                transcriber = Transcriber("cuda", compute_type or GPU_COMPUTE_TYPE, threads, languages)
                transcriber.warm_up()  # memory and library problems only show up on first use
                return transcriber
            except RuntimeError as exc:
                problem = str(exc)
        if device == "cuda":
            raise ModelProblem(f"Cannot use the graphics card: {problem}")
        note = f"Graphics card not used: {problem}. Using the processor, which is much slower."
        compute_type = None
    transcriber = Transcriber("cpu", compute_type or "int8", threads, languages)
    transcriber.note = note
    return transcriber


class Transcriber:
    note: str | None = None  # something the user should know, such as why the processor is used

    def __init__(self, device: str, compute_type: str, threads: int, languages: set[str]) -> None:
        from faster_whisper import WhisperModel

        self.device, self.compute_type = device, compute_type
        self.models = {}
        for language in sorted(languages):
            path = SPEECH_MODELS[language]
            if not (path / "model.bin").exists():
                raise ModelProblem(f"Speech model missing: {path}\n"
                                   "Run: uv run python scripts/prepare_models.py download-speech")
            self.models[language] = WhisperModel(str(path), device=device, compute_type=compute_type,
                                                 cpu_threads=threads, local_files_only=True)
        if "bn" in self.models:
            self.models["bn"].max_length = BENGALI_MAX_LENGTH

    def warm_up(self) -> None:
        for language in self.models:
            self.transcribe(np.zeros(16000, dtype=np.float32), language)

    def detect(self, audio: np.ndarray) -> tuple[float, float]:
        """The Bengali and English scores."""
        scores = dict(self.models["en"].detect_language(audio)[2])
        return scores.get("bn", 0.0), scores.get("en", 0.0)

    def transcribe(self, audio: np.ndarray, language: str, beam_size: int | None = None) -> Transcript:
        """`language` must be "bn" or "en"; Whisper has no "auto"."""
        model, seconds = self.models[language], len(audio) / 16000
        most = MOST_TOKENS[0] + int(MOST_TOKENS[1] * min(seconds, 30))  # it works on 30 seconds at a time
        segments, _ = model.transcribe(
            np.concatenate([audio, np.zeros(int(END_SILENCE * 16000), dtype=np.float32)]), language=language, task="transcribe", beam_size=beam_size or BEAM[language], temperature=0.0,
            without_timestamps=True, condition_on_previous_text=False, vad_filter=False,
            max_new_tokens=min(most, model.max_length - 10),  # leaves room for the prompt
        )
        parts = list(segments)  # transcribe() is lazy: this does the work
        text = " ".join(" ".join(p.text for p in parts).split())
        tokens = tuple(t for p in parts for t in p.tokens)
        if len(tokens) > RUNAWAY_TOKENS[0] + RUNAWAY_TOKENS[1] * seconds:
            log.warning("too much text for %.1f seconds of speech; repeats are removed", seconds)
            text = cut_repeats(text)
        # The average for each token, counting the end mark of each part.
        total = sum(p.avg_logprob * (len(p.tokens) + 1) for p in parts)
        return Transcript(language, text, tokens, total / (len(tokens) + len(parts)) if parts else 0.0)

    def time_words(self, audio: np.ndarray, transcript: Transcript) -> list[Word] | None:
        """When each word was said, or None if that cannot be worked out.

        This only times words that are already written. Asking for word times while transcribing made the
        Bengali model add invented, repeated words.
        """
        try:
            return self._time_words(audio, transcript)
        except Exception:  # noqa: BLE001 - times are a help, not a need: the text alone still works
            log.exception("could not time the words")
            return None

    def _time_words(self, audio: np.ndarray, transcript: Transcript) -> list[Word] | None:
        from faster_whisper.audio import pad_or_trim
        from faster_whisper.tokenizer import Tokenizer

        model = self.models[transcript.language]
        tokenizer = Tokenizer(model.hf_tokenizer, model.model.is_multilingual, task="transcribe",
                              language=transcript.language)
        tokens = [t for t in transcript.tokens if t < tokenizer.eot]
        features = model.feature_extractor(audio)
        frames = features.shape[-1] - 1
        if not tokens or frames > model.feature_extractor.nb_max_frames:
            return None
        encoded = model.encode(pad_or_trim(features[..., :frames]))
        timings = model.find_alignment(tokenizer, [tokens], encoded, frames)[0]
        words = join_words([(t["word"], float(t["start"]), float(t["end"])) for t in timings])
        # Only useful if they are exactly the words of the text.
        return words if [w.text for w in words] == transcript.text.split() else None
