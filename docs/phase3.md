# Phase 3: live test in the terminal

Run from the project folder. This records, writes down and translates speech. There is no window yet.

```bash
uv run python scripts/try_live.py
```

Wait for "Listening", then speak or play a video. Each piece of speech appears as text, and its translation
follows after `=>` with the same number. Press Ctrl+C to stop recording; speech that is still waiting is
then finished. Press Ctrl+C a second time to skip it.

| Option | What it does |
| --- | --- |
| `--source mic` or `--source computer` | Listens to one source only |
| `--lang bn` or `--lang en` | Uses one language instead of detecting it each time |
| `--minutes 10` | Stops by itself after 10 minutes |
| `--mic NAME`, `--speaker NAME` | Uses the device whose name contains NAME |
| `--file clip.wav` | Uses an audio file instead of live sound |

**Privacy:** audio and text stay in memory and are never saved. No network connections are made.

## What to check by hand

Use headphones, or the microphone will also hear the computer.

1. **Bengali, several sentences:** run with `--source mic`. Say four or five sentences without stopping for long
   between them, ending with "ধন্যবাদ". Every sentence, including the last, should be in the translation.
2. **Hesitating:** stop briefly in the middle of a Bengali sentence. There should be no "।" where you hesitated.
3. **English:** say two or three sentences. They should be marked English and translated into Bengali.
4. **Switching:** speak Bengali, then English, then Bengali. Check that the language is right each time.
5. **Both sources:** talk while a video plays. "You" and "Others" should each have the right text.
6. **Stopping:** press Ctrl+C just after speaking. The last sentence should still be written and translated.

If something is wrong, note what you said and what appeared.

## How Bengali sentence breaks work

The Bengali model writes little punctuation, and the translation model loses sentences without it. So "।" is added:

- at the end of a piece of speech, unless it was cut at the 12-second limit
- where the text clearly shows it, such as before "এখন" or "সুতরাং" after a verb, or around "ধন্যবাদ"
- where a pause of 0.3 seconds or more follows a verb that can end a sentence
- at a pause of 0.5 seconds or more, unless the words on each side belong together
- at the best remaining point, if a sentence is still longer than 15 words

The words are never changed. Removing the added "।" gives back exactly what the model wrote.

## How the language is chosen

The language detector is good for longer speech, but calls most Bengali of one to three words English. So when a
piece is under 4 seconds, both speech models write it down, and the one that is surer of its text is used. This
only applies with `--lang detect`.

## Known limits

- Breaks are a good guess, not perfect. A long sentence may be broken before "and" or "which", and a pause after
  a verb in mid-sentence can add a wrong break. A sentence with no verb and only a short pause can be missed.
- A very short piece can still get the wrong language. If you only speak one language, `--lang bn` or `--lang en`
  avoids this. A sentence that mixes Bengali and English words is written by one model, in one language.
- Speech with no pause for 12 seconds is cut there, so a sentence can be split between two pieces, which are
  translated separately.
