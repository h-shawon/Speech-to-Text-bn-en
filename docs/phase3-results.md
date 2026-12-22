# Phase 3 results

Tested on 22 December 2026 with `scripts/try_live.py`. Steps are in `docs/phase3.md`.

## Hand test

The first test found one problem, which was fixed. The second test was done after the fix.

| Check | Result |
| --- | --- |
| Several Bengali sentences | First test: "ধন্যবাদ" was written as English, "I don't know but". Fixed, see below |
| Short Bengali, second test | 4 of 4 right |
| Short English, second test | All right |
| Hesitating | No problem |
| Switching language | Fine |
| Both sources | OK |
| Stopping, second test | The last sentence appeared |
| Normal conversation, second test | Easy to follow, but "laptop" was wrong |

**"Laptop":** the translation model gives the right word for "ল্যাপটপ" and for the misspelling "লেপটপ", in all six
sentences tried. So the speech model most likely misheard it. The wrong text was not noted, so this is not certain.
English words inside Bengali speech may be misheard again. Nothing was changed for this one word.

**Decision:** Phase 3 is complete.

## The language problem

The language detector calls most Bengali of one to three words English, and the English model then invents a
sentence. Now, for pieces under 4 seconds, both speech models write the piece down. The choice uses the
detector's scores, how sure each model is, and that source's previous language.

Measured on short clips cut from public recordings of real people (FLEURS), with half the recordings kept out of
the tuning. These are the results for that half, 18 Bengali and 25 English clips:

| | Bengali clips given to English | English clips given to Bengali |
| --- | --- | --- |
| Before | 5 of 18 | 0 of 25 |
| After | 0 of 18 | 0 or 1 of 25, depending on the previous language |

This is a small sample of read speech, so it does not prove how well it works in conversation.
Word timing also failed when the text had punctuation in it, which lost the pauses. That is fixed.

## Network connections

`onnxruntime` sent usage reports to Microsoft by default, in Phase 2 as well. They held the processor, system
version, a device ID and the path of Python in this project. No speech text was found in the stored report.
They are now turned off in `src/speech_translator/__init__.py`, and `tests/test_no_network.py` checks this.
