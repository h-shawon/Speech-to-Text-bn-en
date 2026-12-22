"""Report this computer's processor, memory, graphics card, sound system and free disk space.

Run:  uv run python scripts/check_system.py

Makes no network connections and records no audio.
"""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
MODELS = PROJECT / "models"

EXPECTED_MODELS = {
    "Bengali speech model": MODELS / "speech" / "bangla-asr-whisper-medium-ct2" / "model.bin",
    "English speech model (Whisper small)": MODELS / "speech" / "whisper-small" / "model.bin",
    "Translation Bengali -> English": MODELS / "translation" / "banglat5_nmt_bn_en-ct2" / "model.bin",
    "Translation English -> Bengali": MODELS / "translation" / "banglat5_nmt_en_bn-ct2" / "model.bin",
}


def run(cmd: list[str]) -> str | None:
    if shutil.which(cmd[0]) is None:
        return None
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def gb(n_bytes: float) -> str:
    return f"{n_bytes / 1024**3:.1f} GB"


def heading(title: str) -> None:
    print(f"\n== {title} ==")


def check_cpu() -> None:
    heading("Processor")
    model, flags = "unknown", set()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name") and model == "unknown":
                model = line.split(":", 1)[1].strip()
            elif line.startswith("flags") and not flags:
                flags = set(line.split(":", 1)[1].split())
    except OSError:
        pass
    print(f"Model:    {model}")
    print(f"Threads:  {os.cpu_count()}")
    print(f"AVX2:     {'yes' if 'avx2' in flags else 'no'} (needed for fast int8 speech on the processor)")
    print(f"AVX-512:  {'yes' if 'avx512f' in flags else 'no'}")


def meminfo() -> dict[str, int]:
    info = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        info[key] = int(value.split()[0]) * 1024
    return info


def check_memory() -> None:
    heading("Memory")
    m = meminfo()
    print(f"Total:     {gb(m['MemTotal'])}")
    print(f"Available: {gb(m['MemAvailable'])} right now")
    print(f"Swap:      {gb(m.get('SwapTotal', 0))}")
    if m["MemAvailable"] < 4 * 1024**3:
        print("Warning: under 4 GB available. Close other programs before testing.")


def can_load(names: list[str]) -> str | None:
    for name in names:
        try:
            ctypes.CDLL(name)
            return name
        except OSError:
            continue
    return None


def check_gpu() -> None:
    heading("Graphics card")
    smi = run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version,compute_cap",
               "--format=csv,noheader"])
    if not smi:
        print("No NVIDIA card found (or its driver is not loaded). Speech will run on the processor.")
        return
    for line in smi.splitlines():
        name, total, used, driver, cap = [p.strip() for p in line.split(",")]
        print(f"NVIDIA:   {name}, {total} memory ({used} in use), driver {driver}, compute {cap}")
    try:
        import ctranslate2

        count = ctranslate2.get_cuda_device_count()
        print(f"Speech engine sees {count} CUDA device(s).")
        if count:
            print(f"GPU compute types: {sorted(ctranslate2.get_supported_compute_types('cuda'))}")
    except Exception as exc:  # noqa: BLE001 - report, don't crash
        print(f"Could not ask the speech engine about the card: {exc}")
    cublas = can_load(["libcublas.so.12"])
    cudnn = can_load(["libcudnn.so.9", "libcudnn_ops.so.9"])
    print(f"CUDA 12 cuBLAS library: {'found' if cublas else 'missing'}")
    print(f"cuDNN 9 library:        {'found' if cudnn else 'missing'}")
    if not (cublas and cudnn):
        print("The card cannot be used for speech until these libraries are installed.")
        print("They come as Python packages (nvidia-cublas-cu12, nvidia-cudnn-cu12), roughly 1.5 GB to download.")


def check_sound() -> None:
    heading("Sound system")
    info = run(["pactl", "info"])
    if info:
        for line in info.splitlines():
            if line.startswith(("Server Name", "Default Sink", "Default Source")):
                print(line)
    else:
        status = run(["wpctl", "status"])
        if status:
            print("pactl is not installed (package pulseaudio-utils). Using wpctl instead.")
            first = status.splitlines()[0] if status else ""
            print(first)
        else:
            print("Neither pactl nor wpctl answered. Is PipeWire or PulseAudio running?")
    try:
        import soundcard as sc
    except Exception as exc:  # noqa: BLE001
        print(f"The audio library could not start: {exc}")
        return
    try:
        mics = sc.all_microphones()
        loops = [m for m in sc.all_microphones(include_loopback=True) if m.isloopback]
        speakers = sc.all_speakers()
        print(f"Microphones:      {[m.name for m in mics] or 'none'}")
        print(f"Default mic:      {sc.default_microphone().name if mics else 'none'}")
        print(f"Speakers:         {[s.name for s in speakers] or 'none'}")
        default_speaker = sc.default_speaker().name if speakers else "none"
        print(f"Default speaker:  {default_speaker}")
        print(f"Computer audio (loopback) sources: {[m.name for m in loops] or 'none'}")
        if "Dummy" in default_speaker:
            print("Note: the default output is 'Dummy Output', so no real speaker or headphones are active.")
            print("      Computer audio capture (Phase 2) needs a real output, such as headphones.")
    except Exception as exc:  # noqa: BLE001
        print(f"Could not list audio devices: {exc}")


def folder_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) if path.exists() else 0


def check_disk() -> None:
    heading("Disk space")
    usage = shutil.disk_usage(PROJECT)
    print(f"Free where the project lives: {gb(usage.free)} of {gb(usage.total)}")
    print("Needed: about 3.5 GB for the finished app, about 8 GB free during setup.")
    if usage.free < 8 * 1024**3:
        print("Warning: under 8 GB free.")
    print(f"models/ uses:     {gb(folder_size(MODELS))}")
    tmp = PROJECT / "build-tmp"
    if tmp.exists():
        print(f"build-tmp/ uses:  {gb(folder_size(tmp))} (temporary conversion files)")


def check_models() -> None:
    heading("Models")
    for label, path in EXPECTED_MODELS.items():
        print(f"{'ready  ' if path.exists() else 'missing'}  {label}")
    print(f"ffmpeg (for loading audio files): {'found' if shutil.which('ffmpeg') else 'missing'}")


def main() -> None:
    print(f"System: {platform.system()} {platform.release()}, Python {platform.python_version()}")
    check_cpu()
    check_memory()
    check_gpu()
    check_sound()
    check_disk()
    check_models()


if __name__ == "__main__":
    main()
