# Phase 5 results

Tested on 30 December 2026, after restarting the computer. Steps for the hand tests are in `docs/phase5.md`.

## Hand tests

Both were done by the user after the fix below was committed, and reported as OK. No details were given, such as the
largest "Catching up" number or single wrong words.

| Test | Result |
| --- | --- |
| Online meeting, 30 minutes | OK |
| Face to face | OK |

**Decision:** Phase 5 is complete, and with it the app.

## 30-minute test with recordings

The real app ran for 30 minutes with both sources and Translate on. It listened to 26 minutes of Bengali and
English, read by real people (FLEURS recordings), through virtual devices and not the real microphone. The clips
came round about one and a half times. The app ran with networking completely cut off.

| Check | Result |
| --- | --- |
| Memory | 1.99 GB after 2 minutes, 2.00 GB after 30. It grew by 2 MB in the last 20 minutes |
| Graphics memory | Steady |
| Recording | 1,803.6 seconds received from each source, in 1,803.5 to 1,803.7 seconds |
| Lines | 194, all translated except one in which no words were recognised |
| Saved file | The same text as the window, in both sections |
| Internet off | Everything worked |
| Delay after a piece of speech ends | Usually 1.2 seconds, 5.4 at most |
| Waiting | Never more than 2 pieces, so it kept up |
| Longest freeze of the window | 0.09 seconds |
| Closing | Every thread ended |

This does not show how accurate the text is in a real conversation: people read these sentences aloud, one at a time.

## Problem found and fixed: an invented English sentence

A 9-second Bengali sentence full of foreign names was taken for English, and the English model invented "I don't
think so" four times. Pieces under 4 seconds were already checked with both models, but longer ones were not. Now a
longer piece is also checked with both if the English model is unsure of its text.

On 117 longer pieces of the same recordings, the language was right for all except this one. Correct English was
always well above the limit chosen (-0.53 or better, limit -0.6), and Bengali taken for English well below (-0.83
or worse, 5 pieces). This rests on few examples. Afterwards, that minute was played to the whole app again and every
sentence was given the right language. The 30-minute test was done before this fix and not repeated.

## Slow graphics card

Fixed by restarting the computer, as expected in `docs/phase4-results.md`.

## Menu shortcut

`scripts/menu_shortcut.py` adds it. The app opened from it, made no network connections and closed properly.

The automated tests pass (161).
