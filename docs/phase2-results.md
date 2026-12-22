# Phase 2 results

Tested on 22 December 2026 with `scripts/try_audio.py`, using the laptop's built-in microphone at 30% volume.

**Decision: Phase 2 is complete.** The user reported that all devices work and take proper input.

## Tested by hand

| Check | User's result |
| --- | --- |
| Silence | Picks up a little outside noise (see below) |
| Microphone | OK |
| Video sound | OK |
| Both together | OK |
| 10-minute run | Everything all right |

## Outside noise

The user did not say whether the noise only moved the level bar or also printed lines. A follow-up measured
45 seconds of the same microphone and room, saving no audio:

- Room noise was about -37 dB, enough to move the level bar.
- The highest speech score was 0.22. A segment needs 0.5, so none was made.

Nothing was changed, because a stricter detector could miss quiet speech. Real voices from outside the room
can still be picked up, since they are speech. If noise does print lines in Phase 3 or 5, look at this again.

## Tested automatically

- 10 minutes on a virtual microphone and speaker with computer-generated English speech: all 88 clips were
  captured, 44 for each label. Each source recorded 604.9 of 605.0 seconds, and memory stayed at about 100 MB.
- Unplugging a virtual speaker stopped that source with a message, and the microphone carried on.

## Good to know for later phases

- **Microphone volume matters.** At 100% the built-in microphone was constantly at full volume and distorted,
  even at rest. The test command warns about this. The window (Phase 4) should too.
- **`Segment.at_pause`** is False when long speech was cut at the 12-second limit. Phase 3 should not treat
  that cut as the end of a sentence.

## Not confirmed

- Bengali speech: the user's report did not mention it separately.
- Unplugging a real device while recording.
