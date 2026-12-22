"""Phase 3 test: listen, write down Bengali and English speech, and translate it, in the terminal.

Examples:
  uv run python scripts/try_live.py                        # microphone and computer audio, detect the language
  uv run python scripts/try_live.py --source mic --lang bn
  uv run python scripts/try_live.py --file clip.wav        # an audio file instead of live sound

Press Ctrl+C to stop recording. Speech that is still waiting is then finished; press Ctrl+C again to skip it.
Audio and text are kept in memory only and never saved. No network connections are made.
"""

from __future__ import annotations

import argparse
import logging
import queue
import sys
import time
from pathlib import Path

from speech_translator.audio import OTHERS, YOU, AudioProblem, find_device
from speech_translator.pipeline import Failed, Finished, Line, Pipeline, Ready, Waiting
from speech_translator.segmenter import SAMPLE_RATE, Segmenter

NAMES = {"bn": "Bengali", "en": "English"}


def show(line: Line, translated: bool) -> None:
    if translated:  # the original is already on the screen
        print(f"  {line.id:>3}  =>  {line.translation or line.problem}", flush=True)
        return
    clock = f"{line.spoken_at:%H:%M:%S}" if line.spoken_at else ""
    what = line.text or line.problem or "(no words recognised)"
    print(f"\n  {line.id:>3}  {clock}  {line.label}  [{NAMES.get(line.language, '?')}, {line.seconds:.1f} s]\n"
          f"       {what}", flush=True)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["mic", "computer", "both"], default="both")
    p.add_argument("--lang", choices=["bn", "en", "detect"], default="detect")
    p.add_argument("--mic", metavar="NAME", help="part of the microphone's name (default: the system default)")
    p.add_argument("--speaker", metavar="NAME", help="part of the speaker's name (default: the system default)")
    p.add_argument("--minutes", type=float, help="stop after this long (default: run until Ctrl+C)")
    p.add_argument("--file", type=Path, help="use this audio file instead of live sound")
    args = p.parse_args()
    logging.basicConfig(level=logging.CRITICAL)  # problems are shown in plain words instead

    devices = {}
    if not args.file:
        if args.source in ("mic", "both"):
            devices[YOU] = find_device(False, args.mic)
        if args.source in ("computer", "both"):
            devices[OTHERS] = find_device(True, args.speaker)
        for label, device in devices.items():
            print(f"{label:<6} = {device.name}")

    events: queue.Queue = queue.Queue()
    pipeline = Pipeline(events.put, language=args.lang)
    print("Loading the models...", flush=True)
    pipeline.start()

    loaded, shown, told, failed = set(), set(), {}, False
    started = None
    stopping = finished = False
    while not finished:
        try:
            if started is None and len(loaded) == 2:
                started = time.monotonic()
                if args.file:
                    from try_speech import load_audio_file

                    segmenter = Segmenter("File")
                    audio = load_audio_file(args.file)
                    print(f"Reading {args.file} ({len(audio) / SAMPLE_RATE:.1f} s).")
                    for segment in segmenter.feed(audio) + segmenter.flush():
                        pipeline.submit(segment)
                    pipeline.stop()
                    stopping = True
                    if pipeline.wait(0):
                        finished = True
                        print("No speech was found.")
                else:
                    pipeline.listen(devices)
                    print("Listening. Press Ctrl+C to stop.", flush=True)
            for r in pipeline.recorders:
                if r.problem != told.get(r.label):
                    told[r.label] = r.problem
                    print(f"\n{r.label}: {r.problem or 'sound is arriving again.'}", flush=True)
            if args.minutes and started and not stopping and time.monotonic() - started > args.minutes * 60:
                raise KeyboardInterrupt
            try:
                event = events.get(timeout=0.1)
            except queue.Empty:
                continue
            if isinstance(event, Line):
                show(event, event.id in shown)
                shown.add(event.id)
            elif isinstance(event, Ready):
                loaded.add(event.part)
                print(f"  {event.part} ready" + (f". {event.note}" if event.note else ""), flush=True)
            elif isinstance(event, Failed):
                loaded.add(event.part)
                print(f"\n{event.problem}", flush=True)
                if event.part == "speech":
                    failed = finished = True  # there is nothing to show without it
                else:
                    print("Speech will still be written down, without translations.\n", flush=True)
            elif isinstance(event, Waiting) and event.count > 2 and not args.file:
                print(f"  ... catching up: {event.count} waiting", flush=True)
            elif isinstance(event, Finished):
                finished = True
        except KeyboardInterrupt:
            if stopping or started is None:
                print("\nStopped without finishing.")
                return 1
            stopping = True
            print("\nStopped recording. Finishing what is waiting...", flush=True)
            pipeline.stop()
    print(f"\nFinished. {len(shown)} pieces of speech.")
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except AudioProblem as problem:
        sys.exit(str(problem))
