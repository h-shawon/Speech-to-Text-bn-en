# Phase 1 results

Tested on 22 December 2026 with the user's own voice: five Bengali and five English clips, recorded with
`scripts/try_speech.py`. Speech ran on the GTX 1660 Ti (`int8_float32`), translation on the processor.
The full text stays in `transcripts/phase1.jsonl`, which is not in git.

**Recommendation: continue to Phase 2,** once the user confirms that the Bengali text matches what they
said. Bengali sentence breaks must be solved in Phase 3, because translations lose content without them.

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

The target is under 5 seconds for a 10-second clip. The slowest clip took 2.2 seconds, translation included.

## Speech text

The user has not yet said what was actually spoken, so there is no error rate. These notes come only
from reading the text.

- **Bengali:** all five clips read as natural, connected sentences. One doubtful phrase: "টেস্টিং ফেস"
  in clip 1. The model writes **no punctuation at all**.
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

**English to Bengali is mostly understandable but weak on technical words:**

- Clip 9: "undergraduate" became "স্নাতকোত্তর" (postgraduate), which reverses the meaning.
- Clip 8: "concavity" became "গর্ত" (a hole).
- Clip 10: the translation is confused, partly because of "owns law".

These clips were mostly course descriptions. Casual English was not tested.

## Decision table

| Planned result | Verdict |
| --- | --- |
| Text is useful, and a 10-second clip takes under 5 seconds | **Met for speed. Text looks useful; user to confirm** |
| Text is useful but slow | Does not apply |
| Bengali text is poor | No sign of it; user to confirm |
| Translation is poor | Partly. Bengali to English is fixed by sentence breaks, so the backup models are not needed for that. English to Bengali needs a check with everyday speech |

## What this changes

- **Phase 2:** no change. Cutting at pauses will supply some of the sentence breaks.
- **Phase 3:** add Bengali sentence breaks automatically, using pauses in speech as well as the text, with
  tests based on clips 2, 3 and 5. The hand-made breaks above show the
  benefit, but automatic breaks are not built or tested yet.

## Not tested yet

- What was really said, compared with the text
- Short English clips: all five were over 20 seconds, and the plan asks for 5 to 15
- Casual English, background noise and names, unless some clips included them
- Automatic language detection on the user's voice
