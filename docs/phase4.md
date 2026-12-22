# Phase 4: the window

Run from the project folder:

```bash
uv run python -m speech_translator
```

The models load in the background, which can take 10 seconds or so. You can press Start straight away: speech
waits until they are ready.

| Part | What it does |
| --- | --- |
| Source | Microphone ("You"), computer audio ("Others"), or both. Can be changed while stopped |
| Language | Detect, Bengali or English. Can be changed at any time |
| Start / Stop | Stop ends recording, then finishes the speech that is waiting |
| Keep on top | Keeps the window above others, such as a meeting |
| Settings | Chooses the exact microphone and speaker |
| Copy | Copies the selected lines, or all of them if none are selected (also Ctrl+C) |
| Clear | Removes all lines. Asks first if they have not been saved |
| Save | Saves a text file with the same text as the window (also Ctrl+S) |
| Retry | Appears if translation could not be loaded. Translates the lines that missed out |

New lines are followed automatically. Scroll up to stop following, and back to the end to follow again.

**Privacy:** audio is never saved, and text only when you press Save. No network connections are made. Your
choices, but no speech or text, are kept in `~/.config/speech-translator/settings.json`.

## What to check by hand

Use headphones, or the microphone will also hear the computer.

1. **Speaking:** press Start and speak Bengali, then English. The text should appear first, then its translation.
2. **Bengali letters:** check that they are drawn correctly, including joined letters such as "ন্ত" and "ক্ষ".
3. **Both sources:** talk while a video plays. Both level bars should move, and the labels should be right.
4. **Keep on top:** turn it on, then click another window. The translator should stay in front.
5. **Scrolling:** with more lines than fit, scroll up while speaking. The view should stay where you put it.
6. **Settings:** choose your microphone by name, press OK and Start. It should be remembered after a restart.
7. **Copy, Save and Clear:** paste a copy somewhere, and open the saved file.
8. **Closing:** close the window while it is listening. It should offer to save, then close.
9. **Unplugging:** if you have a USB or Bluetooth headset, disconnect it while listening. A message should appear.

## If it becomes slow

"Catching up: N waiting" means speech arrives faster than it is written down. Nothing is lost.
On 22 December 2026 the graphics card stayed in a low-power state after the laptop had been asleep, which made
speech about four times slower. If that happens, restart the computer.
