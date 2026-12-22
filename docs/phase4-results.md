# Phase 4 results

Tested on 22 December 2026 with `uv run python -m speech_translator`. Steps are in `docs/phase4.md`.

## Changes after the first version

Asked for after trying the window:

- The original is above the translation, each with its own Copy button. The time and speaker are only in saved files.
- A Translate switch, off at first. While it is off, nothing is translated and the section is hidden.
- Text and translations appear word by word, after each pause in speech.

**Repeated words, fixed.** Pressing Stop in the middle of a sentence could make the speech model repeat its last
words many times: three app runs in a row with the same recording. Speech that ends without any silence causes it.
Half a second of silence is now added, the length of the text is limited, and repeats are cut from text that is far
too long for its speech. Afterwards, that recording and 13 other cut-off pieces of real Bengali had no repeats, and 19 short
phrases were all given the right language. The last word or two of a cut-off sentence can still be wrong.

These changes were checked with recordings, not the real microphone.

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

The automated tests pass (134 then, 155 after the changes above). They use made-up models and devices for the window, so they do not prove that
real devices work.

## Slow graphics card

Speech took about 4 seconds for 10 seconds of Bengali, against about 1 second before. It was just as slow
without the window. The graphics card was held to about 24 W in a low-power state. The laptop had slept and
woken shortly before, which is the likely cause. Speed after a restart has not been measured.
