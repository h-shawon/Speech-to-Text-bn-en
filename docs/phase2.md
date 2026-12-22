# Phase 2: audio test

Run from the project folder. This records and finds speech; it does not write down or translate anything yet.

```bash
uv run python scripts/try_audio.py
```

The bottom line shows live levels for the microphone ("You") and computer audio ("Others"). `*` means
speech is being heard now. Each finished piece of speech prints its start, end, label and length.
Press Ctrl+C to stop and see a summary.

| Option | What it does |
| --- | --- |
| `--source mic` or `--source computer` | Listens to one source only |
| `--minutes 10` | Stops by itself after 10 minutes |
| `--list` | Lists the devices |
| `--mic NAME`, `--speaker NAME` | Uses the device whose name contains NAME |

**Privacy:** audio stays in memory and is never saved. No network connections are made.

## What to check by hand

Use headphones, or the microphone will also hear the computer.

1. **Quiet:** say nothing and play nothing for 30 seconds. No lines should appear.
2. **Microphone:** say two sentences, with a full second of silence between them. Two "You" lines should appear.
3. **Computer audio:** play a video with speech. "Others" lines should appear, and no "You" lines.
4. **Both:** talk while the video plays. Both labels should appear, with sensible times.
5. **Bengali:** repeat step 2 in Bengali.
6. **Ten minutes:** run with `--minutes 10` during a video. In the summary, "recorded" and the time it took
   should nearly match, with no problem reported.

## How it decides

- About 0.6 seconds of silence ends a segment. Shorter pauses do not.
- A segment is at most 12 seconds. Longer speech is cut at a short pause, or at the quietest place if there
  is none, and carries on in the next segment with nothing lost.
- 0.2 seconds are kept before and after the speech. Sounds under 0.3 seconds are ignored and counted.
- If a device is unplugged, that source stops with a message and the other carries on. Without this check, the
  sound system silently switches to another device, which could put the wrong label on speech.
- If you change the default speaker or microphone while it runs, restart it to use the new one.
