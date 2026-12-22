# Phase 1 results

Tested on 22 December 2026 with the user's own voice: 18 clips recorded with `scripts/try_speech.py`. The
first ten are five Bengali and five English; clips 11 to 18 are the follow-up tests. Speech ran on the GTX 1660 Ti (`int8_float32`), translation on the processor.
The full text stays in `transcripts/phase1.jsonl`, which is not in git.

**Decision: continue to Phase 2.** The user confirmed that the Bengali text is correct, casual English is
good and language detection works. Bengali sentence breaks must be solved in Phase 3, because translations lose content without them.

## Speed

| Clip | Language | Length | Transcribe | Translate | Transcribe, per 10 s of audio |
| --- | --- | --- | --- | --- | --- |
| 1 | Bengali | 19.4 s | 1.25 s | 0.88 s | 0.6 s |
| 2 | Bengali | 10.9 s | 0.87 s | 0.81 s | 0.8 s |
| 3 | Bengali | 13.2 s | 1.26 s | 0.91 s | 1.0 s |
| 4 | Bengali | 12.5 s | 1.18 s | 0.59 s | 0.9 s |
| 5 | Bengali | 10.6 s | 1.03 s | 0.61 s | 1.0 s |
| 6 | English | 21.1 s | 0.37 s | 0.56 s | 0.2 s |
| 7 | English | 30.0 s | 0.39 s | 0.56 s | 0.1 s |
| 8 | English | 27.1 s | 0.35 s | 0.60 s | 0.1 s |
| 9 | English | 30.0 s | 0.45 s | 0.76 s | 0.2 s |
| 10 | English | 30.0 s | 0.38 s | 0.59 s | 0.1 s |

Clips 11 to 18 were just as fast: 1.2 seconds or less to transcribe, plus under 0.2 seconds to detect the
language.

The target is under 5 seconds for a 10-second clip. The slowest of all 18 clips, 16.7 seconds long,
took 3.1 seconds including detection and translation.

## Speech text

The user judged the Bengali clips "all correct" and casual English "good". There is no word-by-word error
rate, because the exact words spoken were not written down. The notes below come from reading the text.

- **Bengali:** clips 1 to 5 read as natural, connected sentences. The model writes **no punctuation at
  all**.
- **English words inside Bengali speech** look less reliable in the follow-up clips: "নেটফোন" where
  "হেডফোন" fits (clip 14), "লংগুয়ে যে" for "language" (clip 12) and "ল্যান্ডস্টা" (clip 18). The end of clip 14
  is also unclear. Mixed Bengali and English is outside version 1.
- **English:** clear, with punctuation. Likely mistakes: "owns law" for "Ohm's law" (clip 10) and
  "numeric reward" (clip 7). "inductors" (clip 10) may be "conductors".
- Clip 9 stops in mid-sentence at the 30-second recording limit. Clips 7 and 10 also reached the limit.

## Translation

**Bengali to English loses content.** Clips 2, 3 and 5 each lost their ending. Clip 2 lost "many people
live here, thank you", and clip 3 lost its last sentence.

The cause is the missing punctuation. The translation model works on one sentence at a time but received
each clip as one long sentence. The same five texts were translated again with sentence breaks and "।"
added by hand:

| Clip | As recorded | With sentence breaks |
| --- | --- | --- |
| 1 | Complete, run together | Complete |
| 2 | Last two sentences missing | Complete |
| 3 | Last sentence missing | Complete |
| 4 | Complete | Complete |
| 5 | Closing thanks missing | Complete |

Changing the length setting instead (`length_penalty` 1.5) helped clip 3 but not clips 2 and 5.

Mistakes in the Bengali text carry into the English. In clip 12, "which language" became "not too tall".

**English to Bengali is mostly understandable but weak on technical words:**

- Clip 9: "undergraduate" became "স্নাতকোত্তর" (postgraduate), which reverses the meaning.
- Clip 8: "concavity" became "গর্ত" (a hole).
- Clip 10: the translation is confused, partly because of "owns law".

Those clips were course descriptions. The casual clips (11, 15, 16 and 17) translated well.

## Language detection

All five clips recorded with `--lang detect` (11, 12, 16, 17 and 18) gave the right language: three English
and two Bengali.

## Decision table

| Planned result | Verdict |
| --- | --- |
| Text is useful, and a 10-second clip takes under 5 seconds | **Met. Continue** |
| Text is useful but slow | Does not apply |
| Bengali text is poor | Does not apply: the user found it correct |
| Translation is poor | Partly. Bengali to English is fixed by sentence breaks, so the backup models are not needed for that. English to Bengali is good for casual speech, weaker for technical words |

## What this changes

- **Phase 2:** no change. Cutting at pauses will supply some of the sentence breaks.
- **Phase 3:** add Bengali sentence breaks automatically, using pauses in speech as well as the text, with
  tests based on clips 2, 3 and 5. The hand-made breaks above show the
  benefit, but automatic breaks are not built or tested yet.

## Ready for Phase 2

- Computer audio capture works: a quiet test tone played through the default output was captured exactly.
- `SoundCard` names the computer audio source after the output, plus `.monitor`. Looking it up by the
  speaker's own name fails.

## Not tested yet

- Background noise and names, unless some clips included them
- Speech from a video or meeting, which is part of Phase 2
