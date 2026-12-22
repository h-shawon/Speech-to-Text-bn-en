"""Phase 1 test: record or load a clip, then print the text, its translation and how long each took.

Examples:
  uv run python scripts/try_speech.py --lang bn             # press Enter to start and stop each clip
  uv run python scripts/try_speech.py --lang en
  uv run python scripts/try_speech.py --lang detect
  uv run python scripts/try_speech.py --lang bn --file clip.wav
  uv run python scripts/try_speech.py --list-mics

Audio is kept in memory only. Nothing is written to disk unless you pass --save-dir.
Works offline: models are loaded from ./models and no network connections are made.
"""

from __future__ import annotations

import os

# Never reach the internet while testing. Set before huggingface_hub is imported.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import argparse
import ctypes
import datetime as dt
import importlib.util
import json
import re
import shutil
import subprocess
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parent.parent
MODELS = PROJECT / "models"
BENGALI_MODEL = MODELS / "speech" / "bangla-asr-whisper-medium-ct2"
ENGLISH_MODEL = MODELS / "speech" / "whisper-small"
TRANSLATION_MODELS = {
    "bn": MODELS / "translation" / "banglat5_nmt_bn_en-ct2",  # Bengali -> English
    "en": MODELS / "translation" / "banglat5_nmt_en_bn-ct2",  # English -> Bengali
}
SAMPLE_RATE = 16000
MAX_CLIP_SECONDS = 30
GPU_COMPUTE_TYPE = "int8_float32"  # fastest correct format measured on the GTX 1660 Ti; float16 is slow there
BENGALI_MAX_LENGTH = 880  # from the Bengali model's page: avoids cutting long transcripts

# ---------------------------------------------------------------- audio


def load_audio_file(path: Path) -> np.ndarray:
    """Decode any audio file to 16 kHz mono float32 with ffmpeg (or a 16 kHz WAV without it)."""
    if shutil.which("ffmpeg"):
        out = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
             "-f", "f32le", "-ac", "1", "-ar", str(SAMPLE_RATE), "-"],
            capture_output=True, check=False,
        )
        if out.returncode != 0:
            raise SystemExit(f"Could not read {path}: {out.stderr.decode(errors='replace').strip()}")
        return np.frombuffer(out.stdout, dtype=np.float32).copy()
    with wave.open(str(path), "rb") as w:
        if w.getframerate() != SAMPLE_RATE or w.getsampwidth() != 2:
            raise SystemExit("Without ffmpeg, only 16 kHz 16-bit WAV files can be read.")
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
        return data.reshape(-1, w.getnchannels()).mean(axis=1)


def save_wav(path: Path, audio: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm.tobytes())


def pick_microphone(name: str | None):
    import soundcard as sc

    mics = sc.all_microphones()
    if not mics:
        raise SystemExit("No microphone found. Plug one in or check the sound settings.")
    if not name:
        return sc.default_microphone()
    matches = [m for m in mics if name.lower() in m.name.lower()]
    if not matches:
        raise SystemExit(f"No microphone matches '{name}'. Run with --list-mics to see the names.")
    return matches[0]


def record_until_enter(mic) -> np.ndarray:
    """Record from mic until the user presses Enter (or MAX_CLIP_SECONDS pass)."""
    stop = threading.Event()
    chunks: list[np.ndarray] = []
    error: list[BaseException] = []
    block = SAMPLE_RATE // 10  # 0.1 s

    def worker() -> None:
        try:
            with mic.recorder(samplerate=SAMPLE_RATE, channels=1, blocksize=block) as rec:
                started = time.monotonic()
                while not stop.is_set():
                    if time.monotonic() - started >= MAX_CLIP_SECONDS:
                        print(f"\n  Reached {MAX_CLIP_SECONDS} s and stopped recording. Press Enter.")
                        return
                    chunks.append(rec.record(numframes=block)[:, 0].astype(np.float32))
        except BaseException as exc:  # noqa: BLE001 - shown to the user below
            error.append(exc)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    # Only this (main) thread reads the keyboard.
    input(f"  Recording... press Enter to stop (stops by itself after {MAX_CLIP_SECONDS} s).")
    stop.set()
    thread.join()
    if error:
        raise SystemExit(f"Recording failed: {error[0]}")
    return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)


# ---------------------------------------------------------------- speech


@dataclass
class SpeechResult:
    language: str
    text: str
    seconds: float
    detect_seconds: float = 0.0
    bn_score: float | None = None
    en_score: float | None = None


def choose_language(probs: list[tuple[str, float]]) -> tuple[str, float, float]:
    """Compare only the Bengali and English scores."""
    scores = dict(probs)
    bn, en = scores.get("bn", 0.0), scores.get("en", 0.0)
    return ("bn" if bn >= en else "en"), bn, en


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


def gpu_memory_mb() -> int | None:
    """Graphics memory used by this process, in MB."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for line in out.splitlines():
        pid, _, used = line.partition(",")
        if pid.strip() == str(os.getpid()) and used.strip().isdigit():
            return int(used)
    return None


def load_speech(device: str, compute_type: str | None, threads: int, langs: set[str]) -> Speech:
    """Load the speech models. "auto" uses the graphics card and falls back to the processor."""
    if device != "cpu":
        problem = gpu_problem()
        if problem is None:
            try:
                speech = Speech("cuda", compute_type or GPU_COMPUTE_TYPE, threads, langs)
                speech.warm_up()  # memory and library problems only show up on first use
                return speech
            except RuntimeError as exc:
                problem = str(exc)
        if device == "cuda":
            raise SystemExit(f"Cannot use the graphics card: {problem}")
        print(f"  Graphics card not used: {problem}. Using the processor instead.")
        compute_type = None
    return Speech("cpu", compute_type or "int8", threads, langs)


class Speech:
    def __init__(self, device: str, compute_type: str, threads: int, langs: set[str]) -> None:
        from faster_whisper import WhisperModel

        self.device, self.compute_type = device, compute_type
        self.models = {}
        for lang, path in (("bn", BENGALI_MODEL), ("en", ENGLISH_MODEL)):
            if lang not in langs:
                continue
            if not (path / "model.bin").exists():
                raise SystemExit(f"Speech model missing: {path}\nRun: uv run python scripts/prepare_models.py download-speech")
            model = WhisperModel(str(path), device=device, compute_type=compute_type,
                                 cpu_threads=threads, local_files_only=True)
            if lang == "bn":
                model.max_length = BENGALI_MAX_LENGTH
            self.models[lang] = model

    def warm_up(self) -> None:
        for lang in self.models:
            self.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), lang, None)

    def transcribe(self, audio: np.ndarray, lang: str, beam_size: int | None) -> SpeechResult:
        detect_seconds, bn_score, en_score = 0.0, None, None
        if lang == "detect":
            started = time.perf_counter()
            _, _, probs = self.models["en"].detect_language(audio)
            lang, bn_score, en_score = choose_language(probs)
            detect_seconds = time.perf_counter() - started
        if beam_size is None:
            beam_size = 1 if lang == "bn" else 5  # Bengali: the model author's settings
        started = time.perf_counter()
        segments, _ = self.models[lang].transcribe(
            audio, language=lang, task="transcribe", beam_size=beam_size, temperature=0.0,
            without_timestamps=True, condition_on_previous_text=False, vad_filter=False,
        )
        text = " ".join(s.text.strip() for s in segments).strip()  # segments is lazy: this does the work
        return SpeechResult(lang, text, time.perf_counter() - started, detect_seconds, bn_score, en_score)


# ---------------------------------------------------------------- translation

_SENTENCE_END = re.compile(r"(?<=[।॥?!])\s*|(?<=\.)\s+")
_TITLE = re.compile(r"(?:^|[\s(])(?:Mr|Mrs|Ms|Dr|Prof|Md|ড|ডা|মো|মোঃ)\.$")


def split_sentences(text: str) -> list[str]:
    """Split at । ॥ ? ! (with or without a following space) and at '.' followed by a space."""
    out: list[str] = []
    for piece in (s.strip() for s in _SENTENCE_END.split(text) if s and s.strip()):
        if out and _TITLE.search(out[-1]):
            out[-1] += " " + piece  # "Dr. Rahman" is one sentence, not two
        else:
            out.append(piece)
    return out


def bengali_full_stop(sentence: str) -> str:
    """End a Bengali sentence with '।' instead of '.', leaving '...' and dots inside it alone."""
    return re.sub(r"(?<![.\s])\s*\.([\"'”’)]*)$", r"।\1", sentence.rstrip())


class Translator:
    """BanglaT5 run with CTranslate2. Loads both directions once."""

    SPECIAL = {"</s>", "<pad>", "<unk>"}

    def __init__(self, device: str = "cpu", threads: int = 0) -> None:
        import ctranslate2
        import sentencepiece as spm
        from normalizer import normalize

        self._normalize = normalize
        self.models, self.tokenizers = {}, {}
        for source, path in TRANSLATION_MODELS.items():
            if not (path / "model.bin").exists() or not (path / "spiece.model").exists():
                raise FileNotFoundError(path)
            self.models[source] = ctranslate2.Translator(str(path), device=device, compute_type="int8",
                                                         intra_threads=threads)
            self.tokenizers[source] = spm.SentencePieceProcessor(model_file=str(path / "spiece.model"))

    def translate(self, text: str, source: str) -> str:
        """Translate into the other language: bn -> en, en -> bn."""
        sentences = split_sentences(text)
        if not sentences:
            return ""
        sp = self.tokenizers[source]
        batch = [sp.encode(self._normalize(s), out_type=str) + ["</s>"] for s in sentences]
        # Generation settings from the models' own config.json: 4 beams, length penalty 0.6.
        results = self.models[source].translate_batch(
            batch, beam_size=4, length_penalty=0.6, max_input_length=512, max_decoding_length=256,
        )
        out = []
        for r in results:
            pieces = [t for t in r.hypotheses[0] if t not in self.SPECIAL]
            sentence = sp.decode_pieces(pieces).strip()
            out.append(bengali_full_stop(sentence) if source == "en" else sentence)
        return " ".join(out)


# ---------------------------------------------------------------- reporting


def memory_mb() -> tuple[int, int]:
    """Current and peak memory of this process, in MB."""
    now = peak = 0
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            now = int(line.split()[1]) // 1024
        elif line.startswith("VmHWM:"):
            peak = int(line.split()[1]) // 1024
    return now, peak


def report(audio: np.ndarray, speech: Speech, translator: Translator | None, args) -> dict:
    seconds = len(audio) / SAMPLE_RATE
    peak = float(np.abs(audio).max()) if len(audio) else 0.0
    print(f"  Clip: {seconds:.1f} s, loudest point {peak:.2f}")
    if seconds < 0.3:
        print("  Too short, skipped.")
        return {}
    if peak < 0.01:
        print("  Warning: almost silent. Check the microphone and its volume.")
    r = speech.transcribe(audio, args.lang, args.beam)
    if args.lang == "detect":
        print(f"  Detected: {r.language}  (bn {r.bn_score:.2f}, en {r.en_score:.2f}) in {r.detect_seconds:.2f} s")
    print(f"  Text [{r.language}]: {r.text or '(nothing heard)'}")
    print(f"  Transcribed in {r.seconds:.2f} s  ({r.seconds / seconds:.2f} s per second of audio)")
    row = {"time": dt.datetime.now().isoformat(timespec="seconds"), "requested_lang": args.lang,
           "lang": r.language, "device": speech.device, "audio_seconds": round(seconds, 2), "text": r.text,
           "transcribe_seconds": round(r.seconds, 2), "detect_seconds": round(r.detect_seconds, 2)}
    if translator and r.text:
        started = time.perf_counter()
        translation = translator.translate(r.text, r.language)
        took = time.perf_counter() - started
        print(f"  Translation [{'en' if r.language == 'bn' else 'bn'}]: {translation}")
        print(f"  Translated in {took:.2f} s")
        row.update(translation=translation, translate_seconds=round(took, 2))
    now, top = memory_mb()
    print(f"  Memory: {now} MB now, {top} MB at most")
    if speech.device == "cuda" and (used := gpu_memory_mb()) is not None:
        print(f"  Graphics memory: {used} MB")
    return row


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lang", choices=["bn", "en", "detect"], default="detect",
                   help="language spoken (default: detect between Bengali and English)")
    p.add_argument("--file", type=Path, nargs="+", help="transcribe these audio files instead of recording")
    p.add_argument("--mic", help="part of the microphone's name (default: the system default)")
    p.add_argument("--list-mics", action="store_true", help="list microphones and exit")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                   help="run speech on the NVIDIA card (cuda), the processor (cpu), or the card if it works (auto, default)")
    p.add_argument("--compute-type", help=f"default: int8 on cpu, {GPU_COMPUTE_TYPE} on cuda")
    p.add_argument("--threads", type=int, default=0, help="processor threads for speech (0 = automatic)")
    p.add_argument("--beam", type=int, help="beam size (default: 1 for Bengali, 5 for English)")
    p.add_argument("--no-translate", action="store_true", help="skip translation")
    p.add_argument("--save-dir", type=Path, help="also save each recording as a WAV file here (off by default)")
    p.add_argument("--log", type=Path, help="append each result as one JSON line to this file (off by default)")
    args = p.parse_args()

    if args.list_mics:
        import soundcard as sc
        for m in sc.all_microphones():
            print(m.name)
        return

    langs = {"bn", "en"} if args.lang == "detect" else {args.lang}
    print(f"Loading speech model(s) {sorted(langs)} ...")
    started = time.perf_counter()
    speech = load_speech(args.device, args.compute_type, args.threads, langs)
    print(f"  loaded in {time.perf_counter() - started:.1f} s on "
          f"{'the graphics card' if speech.device == 'cuda' else 'the processor'} ({speech.compute_type})")

    translator = None
    if not args.no_translate:
        started = time.perf_counter()
        try:
            translator = Translator(threads=args.threads)
            print(f"Translation models loaded in {time.perf_counter() - started:.1f} s")
        except FileNotFoundError as missing:
            print(f"Translation model missing ({missing}); continuing with text only.")
    now, _ = memory_mb()
    print(f"Memory after loading: {now} MB")

    def handle(audio: np.ndarray) -> None:
        row = report(audio, speech, translator, args)
        if row and args.log:
            args.log.parent.mkdir(parents=True, exist_ok=True)
            with args.log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    if args.file:
        for path in args.file:
            print(f"\n{path}")
            handle(load_audio_file(path))
        return

    mic = pick_microphone(args.mic)
    print(f"\nMicrophone: {mic.name}")
    clip = 0
    while True:
        answer = input("\nPress Enter to start a clip, or type q then Enter to quit: ").strip().lower()
        if answer == "q":
            break
        clip += 1
        audio = record_until_enter(mic)
        if args.save_dir:
            path = args.save_dir / f"clip-{dt.datetime.now():%Y%m%d-%H%M%S}-{args.lang}.wav"
            save_wav(path, audio)
            print(f"  Saved {path}")
        handle(audio)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()
