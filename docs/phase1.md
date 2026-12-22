# Phase 1: commands

Run everything from the project folder. The aim is to find out whether Bengali speech and both
translations are accurate and fast enough on this computer before building more.

## 1. Set up (once)

```bash
uv sync
uv run python scripts/check_system.py
uv run python scripts/prepare_models.py plan                  # shows sizes, downloads nothing
uv run python scripts/prepare_models.py download-speech       # about 2.0 GB
uv run python scripts/prepare_models.py convert-translation   # about 2.3 GB, mostly temporary
uv run python scripts/prepare_models.py check-translation     # known sentences, both directions
```

Every downloaded model file is compared with its published size and checksum. If one does not match,
the script stops before converting. If a download is interrupted, run the same command again.

## 2. Test your voice

```bash
uv run python scripts/try_speech.py --lang bn --log transcripts/phase1.jsonl
uv run python scripts/try_speech.py --lang en --log transcripts/phase1.jsonl
```

Press Enter to start a clip, Enter to stop it, and `q` then Enter to quit. For each clip it prints the
text, the translation, the time each took, and the memory used.

Record at least five Bengali and five English clips of 5 to 15 seconds. Include:

- normal talking speed
- some background noise
- names you often use
- casual sentences, to test the translation

Note what you really said for each clip, so mistakes can be counted.

Then try automatic language detection with a few clips of each:

```bash
uv run python scripts/try_speech.py --lang detect
```

Useful options:

| Option | What it does |
| --- | --- |
| `--list-mics` | Lists microphones |
| `--mic NAME` | Uses the microphone whose name contains NAME |
| `--file clip.wav` | Uses an audio file instead of recording |
| `--no-translate` | Skips translation |
| `--device cpu` | Uses the processor even if the graphics card works |

**Privacy:** testing makes no network connections. Audio is never saved unless you add `--save-dir`.
`--log` saves the text only; leave it out to save nothing. `transcripts/` and `recordings/` are
ignored by git.

### Graphics card

Speech uses the NVIDIA card when it works. Otherwise the script says why and uses the processor.
Translation always uses the processor. The one library needed, cuBLAS, is installed in `.venv` by
`uv sync` (about 0.7 GB to download). cuDNN is not needed, because the speech engine is built without it.

Transcribing one 5-second computer-generated English clip on the GTX 1660 Ti, 22 December 2026:

| Setup | English model | Bengali model | Graphics memory, both models |
| --- | --- | --- | --- |
| Card, `int8_float32` (default) | 0.2 s | 0.6 s | 1.2 GB |
| Card, `int8_float16` | 0.3 s | 0.9 s | 1.2 GB |
| Card, `float32` | 0.3 s | 1.1 s | 3.9 GB |
| Card, `float16` | 0.9 s | 2.9 s | 2.2 GB |
| Processor, `int8` | 3.6 to 10.2 s | 12.2 s | none |

The English text for that clip was exactly right in every setup. On 24 more computer-generated English
clips (256 words), `int8_float32` got 6 words wrong, `int8_float16` 5 and `float32` 6, so the fastest
format costs no real accuracy. The Bengali model was only timed on English speech, so none of this says
anything about Bengali accuracy.

## 3. Record the results

Results go in `docs/phase1-results.md`, compared with the planned results there. The speed
target is under 5 seconds to transcribe a 10-second clip.

## 4. Remove the temporary files

Do this only after the translation check looks right.

```bash
uv run python scripts/prepare_models.py show-temp       # lists them, deletes nothing
uv run python scripts/prepare_models.py cleanup --yes   # deletes build-tmp/ only
```
