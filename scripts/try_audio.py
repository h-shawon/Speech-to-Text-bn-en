"""Phase 2 test: show live sound levels, and print each piece of speech with its label and times.

Examples:
  uv run python scripts/try_audio.py                       # microphone and computer audio
  uv run python scripts/try_audio.py --source computer     # or: --source mic
  uv run python scripts/try_audio.py --minutes 10          # stop by itself after 10 minutes
  uv run python scripts/try_audio.py --list                # show the devices

Press Ctrl+C to stop. Audio is kept in memory only and never saved. No network connections are made.
"""

from __future__ import annotations

import argparse
import datetime as dt
import math
import queue
import shutil
import sys
import time

from speech_translator.audio import OTHERS, YOU, AudioProblem, Recorder, find_device, list_devices
from speech_translator.segmenter import Segment

BAR = 20
QUIETEST = -60  # decibels at the left end of the bar
TOO_LOUD_AFTER = 3.0  # seconds at full volume without a break before warning about distortion


def bar(level: float) -> str:
    """A level from 0 to 1 as a bar. Loudness is not linear, so the bar uses decibels."""
    db = 20 * math.log10(max(level, 1e-6))
    filled = round(BAR * min(max((db - QUIETEST) / -QUIETEST, 0), 1))
    return "|" * filled + "." * (BAR - filled)


def describe(segment: Segment) -> str:
    start = segment.spoken_at
    end = start + dt.timedelta(seconds=segment.seconds)

    def clock(t: dt.datetime) -> str:
        return f"{t:%H:%M:%S}.{t.microsecond // 100_000}"

    note = "" if segment.at_pause else "  (long speech, continues in the next line)"
    return f"{clock(start)} to {clock(end)}  {segment.label:<6}  {segment.seconds:4.1f} s{note}"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["mic", "computer", "both"], default="both")
    p.add_argument("--mic", metavar="NAME", help="part of the microphone's name (default: the system default)")
    p.add_argument("--speaker", metavar="NAME", help="part of the speaker's name (default: the system default)")
    p.add_argument("--minutes", type=float, help="stop after this long (default: run until Ctrl+C)")
    p.add_argument("--list", action="store_true", help="list the devices and exit")
    args = p.parse_args()

    if args.list:
        for d in list_devices():
            print(f"{'Computer audio' if d.computer_audio else 'Microphone':<15} {d.name}")
        return 0

    segments: queue.Queue[Segment] = queue.Queue()
    recorders = []
    if args.source in ("mic", "both"):
        recorders.append(Recorder(YOU, find_device(False, args.mic), segments.put))
    if args.source in ("computer", "both"):
        recorders.append(Recorder(OTHERS, find_device(True, args.speaker), segments.put))
    for r in recorders:
        print(f"{r.label:<6} = {r.device.name}")
    print("Listening. Press Ctrl+C to stop. * means speech is being heard now.\n", flush=True)

    live = sys.stdout.isatty()
    counts = {r.label: 0 for r in recorders}
    told: dict[str, str | None] = {}
    not_loud = {r.label: time.monotonic() for r in recorders}  # when each was last below full volume
    warned = set()
    levels = {r.label: 0.0 for r in recorders}
    seen = {r.label: 0.0 for r in recorders}  # seconds recorded at the last look

    def say(text: str) -> None:
        print(("\r\033[K" if live else "") + text, flush=True)

    def print_waiting() -> None:
        while not segments.empty():
            segment = segments.get()
            counts[segment.label] += 1
            say(describe(segment))

    started = time.monotonic()
    for r in recorders:
        r.start()
    try:
        while args.minutes is None or time.monotonic() - started < args.minutes * 60:
            print_waiting()
            for r in recorders:
                if r.problem != told.get(r.label):
                    told[r.label] = r.problem
                    say(f"{r.label}: {r.problem or 'sound is arriving again.'}")
            for r in recorders:
                if r.recorded == seen[r.label] and not r.problem:
                    continue  # no new audio since the last look, which is not the same as silence
                seen[r.label] = r.recorded
                levels[r.label] = r.take_level()
                if levels[r.label] < 0.99:
                    not_loud[r.label] = time.monotonic()
                if (r.label not in warned and r.recorded and not r.problem
                        and time.monotonic() - not_loud[r.label] > TOO_LOUD_AFTER):
                    warned.add(r.label)
                    say(f"{r.label}: constantly at full volume, so speech will be distorted or missed. "
                        "Turn this device down in the sound settings.")
            if live:
                line = "   ".join(f"{r.label} {bar(levels[r.label])} {'*' if r.speaking else ' '}" for r in recorders)
                print("\r\033[K" + line[: shutil.get_terminal_size().columns - 1], end="", flush=True)
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    for r in recorders:
        r.stop()
    print_waiting()

    say("\nStopped.")
    for r in recorders:
        print(f"{r.label:<6} {counts[r.label]} segments, {r.ignored} very short sounds ignored, "
              f"{r.recorded:.1f} s recorded in {r.running_for:.1f} s"
              + (f". Problem: {r.problem}" if r.problem else ""))
    return 1 if any(r.problem for r in recorders) else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except AudioProblem as problem:
        sys.exit(str(problem))
