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

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import threading
import time
import wave
from pathlib import Path

import numpy as np

from speech_translator.models import ModelProblem  # importing the package also turns off all downloads
from speech_translator.transcriber import GPU_COMPUTE_TYPE, Transcriber, choose_language, load_transcriber
from speech_translator.translator import Translator

SAMPLE_RATE = 16000
MAX_CLIP_SECONDS = 30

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


def report(audio: np.ndarray, speech: Transcriber, translator: Translator | None, args) -> dict:
    seconds = len(audio) / SAMPLE_RATE
    peak = float(np.abs(audio).max()) if len(audio) else 0.0
    print(f"  Clip: {seconds:.1f} s, loudest point {peak:.2f}")
    if seconds < 0.3:
        print("  Too short, skipped.")
        return {}
    if peak < 0.01:
        print("  Warning: almost silent. Check the microphone and its volume.")
    language, detect_seconds = args.lang, 0.0
    if language == "detect":
        started = time.perf_counter()
        bn, en = speech.detect(audio)
        language = choose_language(bn, en)
        detect_seconds = time.perf_counter() - started
        print(f"  Detected: {language}  (bn {bn:.2f}, en {en:.2f}) in {detect_seconds:.2f} s")
    started = time.perf_counter()
    r = speech.transcribe(audio, language, args.beam)
    took = time.perf_counter() - started
    print(f"  Text [{r.language}]: {r.text or '(nothing heard)'}")
    print(f"  Transcribed in {took:.2f} s  ({took / seconds:.2f} s per second of audio)")
    row = {"time": dt.datetime.now().isoformat(timespec="seconds"), "requested_lang": args.lang,
           "lang": r.language, "device": speech.device, "audio_seconds": round(seconds, 2), "text": r.text,
           "transcribe_seconds": round(took, 2), "detect_seconds": round(detect_seconds, 2)}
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
    speech = load_transcriber(args.device, args.compute_type, args.threads, langs)
    if speech.note:
        print(f"  {speech.note}")
    print(f"  loaded in {time.perf_counter() - started:.1f} s on "
          f"{'the graphics card' if speech.device == 'cuda' else 'the processor'} ({speech.compute_type})")

    translator = None
    if not args.no_translate:
        started = time.perf_counter()
        try:
            translator = Translator(threads=args.threads)
            print(f"Translation models loaded in {time.perf_counter() - started:.1f} s")
        except ModelProblem as missing:
            print(f"{missing}\nContinuing with text only.")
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
    except ModelProblem as problem:
        raise SystemExit(str(problem)) from None
    except KeyboardInterrupt:
        print()
