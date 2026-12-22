# Phase 4 results

Tested on 22 December 2026 with `uv run python -m speech_translator`. Steps are in `docs/phase4.md`.

## Hand test

Phase 4 was accepted without detailed results, so these are **not confirmed by hand**: speaking into the real
microphone, both sources together, keep on top over another window, scrolling while speaking, remembering the
chosen microphone, closing while listening, and unplugging a device.

## Checked with the real app and models

The app ran on the desktop (GNOME on Wayland, through X11). It listened to recorded Bengali and computer-made
English through virtual devices, not the real microphone.

| Check | Result |
| --- | --- |
| Starting and closing | No errors. Every close exited cleanly, including while loading and in mid-speech |
| Staying responsive | Longest freeze 0.2 seconds, once, while opening |
| Bengali letters | Drawn in Noto Sans Bengali, and look right in screenshots |
| Keep on top | The desktop accepted it, on and off |
| Save and Copy | The same text as the window |
| Long meeting | 1,000 made-up lines: 0.02 seconds at most to add one |
| Network connections | None |
| Loading the models | About 11 seconds |

The 134 automated tests pass. They use made-up models and devices for the window, so they do not prove that
real devices work.

## Slow graphics card

Speech took about 4 seconds for 10 seconds of Bengali, against about 1 second before. It was just as slow
without the window. The graphics card was held to about 24 W in a low-power state. The laptop had slept and
woken shortly before, which is the likely cause. Speed after a restart has not been measured.
