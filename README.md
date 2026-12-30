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

Without an NVIDIA card the processor is used. On a Ryzen 7 3750H, 10 seconds of Bengali then took 17 to 19 seconds,
so that suits short conversations only. The app has been tested on one computer: Kali Linux with a GTX 1660 Ti.

## Setup guide

Most of the time goes on downloads, about 5.2 GB in all. You need the internet and, for steps 1 and 2, an
administrator password. Type each command in a terminal.

### 1. Install the system packages

On Kali, Debian or Ubuntu:

```bash
sudo apt update
sudo apt install git curl libegl1 libgl1 libpulse0 libxcb-cursor0 libxkbcommon-x11-0 fonts-noto-core
```

These draw the window, reach the sound system and show Bengali letters. Many are probably installed already.
Other Linux systems need the same things under other names.

### 2. Check the NVIDIA driver

Skip this if you have no NVIDIA card.

```bash
nvidia-smi
```

It should show your card and a driver version of 525 or later. If it does not, install the driver, then restart:

- Kali or Debian: `sudo apt install nvidia-driver` (Debian needs its "non-free" packages turned on)
- Ubuntu: `sudo ubuntu-drivers install`

You do not need to install CUDA. Step 5 installs the one part the app uses, inside the project folder.

### 3. Install uv

`uv` installs Python 3.12 and the app's packages, without changing the system's own Python.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Close the terminal and open a new one. `uv --version` should now show a version.

### 4. Download the project

```bash
cd ~/Documents
git clone https://github.com/h-shawon/Speech-to-Text-bn-en.git speech-translator
cd speech-translator
```

This puts the project in a new folder, `Documents/speech-translator`. Run all the commands below from this folder.

If you already have the models on another computer, copy its `models` folder into this one and skip steps 6 and 7.

### 5. Install the app's packages

```bash
uv sync
uv run python scripts/check_system.py
```

The first command downloads about 0.9 GB. The second describes the computer. Look for:

- "The card's libraries load, so speech can run on it", if you have an NVIDIA card
- your microphone, and a speaker that is not "Dummy Output"
- at least 8 GB of free disk space

The models are still "missing" at this point.

### 6. Download the speech models (2.0 GB)

```bash
uv run python scripts/prepare_models.py download-speech
```

If a download stops halfway, run the same command again. Every file is checked before it is used.

### 7. Prepare the translation models (2.3 GB, mostly temporary)

```bash
uv run python scripts/prepare_models.py convert-translation
uv run python scripts/prepare_models.py check-translation
```

The first command downloads the original models and makes them smaller. The second translates a few known sentences
in both directions, so you can see that it works. Then delete the temporary files:

```bash
uv run python scripts/prepare_models.py cleanup --yes
```

### 8. Add the app to the desktop menu

```bash
uv run python scripts/menu_shortcut.py
```

### 9. Try it

1. Run `uv run python scripts/check_system.py` again. All four models should be "ready".
2. Open **Speech translator** from the menu, and wait about 10 seconds for "Ready".
3. Press **Start**, say a sentence, and pause. The "Mic level" bar should move, and the text should appear.
4. Play a video. The "Computer level" bar should move too.

Setup is finished, and the app no longer needs the internet.

### Moving the project folder

Delete the `.venv` folder in it, then do steps 5 and 8 again.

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
| The window does not open from the menu | Run `uv run python -m speech_translator` in the project folder, which shows the reason |
| "Could not load the Qt platform plugin" | Install the packages in step 1 |
| Bengali letters appear as boxes | Install `fonts-noto-core` (step 1) |
| `uv: command not found` | Open a new terminal, or repeat step 3 |
| "Speech model missing" | Repeat step 6 |
| Translation could not be loaded | Repeat step 7, then press Retry |

## Remove it

Run `uv run python scripts/menu_shortcut.py --remove`, then delete the project folder and
`~/.config/speech-translator`.

## Licences

The authors of the BanglaT5 translation models allow "non-commercial research purposes only": **do not sell or
publish an app that includes them**. Their text cleaner is CC BY-NC-SA 4.0, which also rules out commercial use.
The Bengali speech model is Apache 2.0.

## For developers

`uv run pytest` runs the tests. `docs/` has the test steps and results of each phase.
