# Local speech translator

A window that writes down Bengali and English speech from your microphone and from the computer's sound, such as
an online meeting, and can translate each into the other. Everything runs on this computer. After setup it needs no internet.

## What you need

| | |
| --- | --- |
| System | 64-bit Intel or AMD Linux from about 2022 or later, with PipeWire or PulseAudio |
| Graphics card | NVIDIA, for live Bengali. The speech models use 1.2 GB of its memory |
| Memory | 8 GB (an estimate). The app itself uses about 2 GB, or 2.4 GB without the card |
| Disk | 4 GB, and about 8 GB free during setup |
| Software | [`uv`](https://docs.astral.sh/uv/), which can also install Python 3.12 |

Without an NVIDIA card the processor is used. On a Ryzen 7 3750H, 10 seconds of Bengali then took 17 to 19 seconds,
so that suits short conversations only. The app has been tested on one computer: Kali Linux with a GTX 1660 Ti.

## Set up

Run these once, in the project folder:

```bash
uv sync                                                       # the app's packages
uv run python scripts/check_system.py                         # checks this computer
uv run python scripts/prepare_models.py download-speech       # about 2.0 GB
uv run python scripts/prepare_models.py convert-translation   # about 2.3 GB, mostly temporary
uv run python scripts/prepare_models.py check-translation     # translates a few known sentences
uv run python scripts/prepare_models.py cleanup --yes         # deletes the temporary files
uv run python scripts/menu_shortcut.py                        # adds the app to the desktop menu
```

If you move the project folder, delete `.venv` in it, then run `uv sync` and the last command again.

## Use

Open **Speech translator** from the menu, or run `uv run python -m speech_translator`.

1. Choose the source: the microphone, the computer's sound, or both.
2. Choose Bengali or English if only one is spoken. Otherwise leave it on Detect.
3. Press **Start** and speak. The text appears after each pause.
4. Turn on **Translate** to see translations below the original.
5. Press **Stop**, then **Copy** or **Save**.

`docs/phase4.md` explains every button.

## Good to know

- **Use headphones** in a meeting. Otherwise the microphone hears the other people too, and their words appear twice.
- **Tell people** when you are writing down what they say. Some places and workplaces require it.
- One microphone cannot tell people in the same room apart, so a saved file calls them all "You".
- Mistakes happen, most often with names and with English words inside Bengali. Check anything important.

## Privacy

Audio is never saved. Text is saved only when you press Save. The app makes no network connections while running.
Your choices, but no speech or text, are kept in `~/.config/speech-translator/settings.json`.

## If something goes wrong

| Problem | What to do |
| --- | --- |
| "Catching up: N waiting" keeps growing | Speech arrives faster than it is written down; nothing is lost. After the laptop has slept, the graphics card can stay slow: restart the computer |
| A level bar does not move | Choose the device by name in Settings |
| "Graphics card not used" | The app still works, but slowly. The message says why |
| The window does not open from the menu | Start it with the command above, which shows the reason |

## Remove it

Run `uv run python scripts/menu_shortcut.py --remove`, then delete the project folder and
`~/.config/speech-translator`.

## Licences

The authors of the BanglaT5 translation models allow "non-commercial research purposes only": **do not sell or
publish an app that includes them**. Their text cleaner is CC BY-NC-SA 4.0, which also rules out commercial use.
The Bengali speech model is Apache 2.0.

## For developers

`uv run pytest` runs the tests. `docs/` has the test steps and results
of each phase.
