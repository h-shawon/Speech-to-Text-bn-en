"""Download the speech models and convert the BanglaT5 translation models for CTranslate2.

Steps (run in this order, or use "all"):
  uv run python scripts/prepare_models.py plan                  # what will be downloaded, and sizes
  uv run python scripts/prepare_models.py download-speech       # about 2.0 GB
  uv run python scripts/prepare_models.py convert-translation   # about 2.0 GB of originals + 0.3 GB of tools
  uv run python scripts/prepare_models.py check-translation     # translate known sentences
  uv run python scripts/prepare_models.py show-temp             # list the temporary files
  uv run python scripts/prepare_models.py cleanup --yes         # delete the temporary files

Conversion uses PyTorch (CPU-only build) and transformers in a throwaway environment under
build-tmp/. The app itself never depends on them.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
MODELS = PROJECT / "models"
TMP = PROJECT / "build-tmp"
CONVERT_VENV = TMP / "convert-venv"
ORIGINALS = TMP / "originals"

# Revisions are pinned so a rerun gets exactly the same files.
SPEECH_MODELS = [
    # (repo, revision, local folder, approximate download)
    ("OmiKhan/bangla-asr-whisper-medium-ct2", "4dec732bf32206b26fa72f13600e1c11e1ec2ad0",
     MODELS / "speech" / "bangla-asr-whisper-medium-ct2", "1.5 GB"),
    ("Systran/faster-whisper-small", "536b0662742c02347bc0e980a01041f333bce120",
     MODELS / "speech" / "whisper-small", "0.5 GB"),
]
TRANSLATION_MODELS = [
    ("csebuetnlp/banglat5_nmt_bn_en", "997417a326d498848f501f5b9a7c6995684b2402",
     MODELS / "translation" / "banglat5_nmt_bn_en-ct2", "1.0 GB"),
    ("csebuetnlp/banglat5_nmt_en_bn", "79c6138c6b8aff5148eabc804264be900e048ae1",
     MODELS / "translation" / "banglat5_nmt_en_bn-ct2", "1.0 GB"),
]
TRANSLATION_FILES = ["config.json", "pytorch_model.bin", "spiece.model",
                     "tokenizer_config.json", "special_tokens_map.json"]
CONVERT_PACKAGES = ["transformers", "sentencepiece", "protobuf", "ctranslate2>=4.9.4"]
TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"

KNOWN_SENTENCES = {
    "bn": [
        "আমি আজ অফিসে যাচ্ছি।",
        "আপনার নাম কী?",
        "আগামীকাল সকাল দশটায় আমাদের একটি মিটিং আছে।",
        "আমি আপনার কথা শুনতে পাচ্ছি না, আবার বলবেন?",
        "ভাই, কেমন আছো? অনেক দিন দেখা হয়নি।",
    ],
    "en": [
        "How are you today?",
        "Please send me the report by Friday.",
        "The meeting has been moved to next week.",
        "I can't hear you, could you say that again?",
        "Let's grab lunch after the call.",
    ],
}


def folder_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) if path.exists() else 0


def gb(n: int) -> str:
    return f"{n / 1024**3:.2f} GB"


def run(cmd: list[str]) -> None:
    print("  $", " ".join(cmd))
    subprocess.run(cmd, check=True)


def plan() -> None:
    print("Speech models (used as they are, no conversion):")
    for repo, _, dest, size in SPEECH_MODELS:
        print(f"  {repo:45} {size:>7}  -> {dest.relative_to(PROJECT)}")
    print("Translation models (downloaded to build-tmp/, converted to int8, originals deleted later):")
    for repo, _, dest, size in TRANSLATION_MODELS:
        print(f"  {repo:45} {size:>7}  -> {dest.relative_to(PROJECT)}")
    print("Conversion tools in build-tmp/convert-venv (temporary): PyTorch CPU build + transformers,")
    print("  about 0.3 GB to download, about 1 GB installed.")
    print(f"Free disk space now: {gb(shutil.disk_usage(PROJECT).free)}")


def file_digest(path: Path, kind: str) -> str:
    """SHA-256 for large files, or git's own blob hash for small ones (what the model site publishes)."""
    digest = hashlib.sha256()
    if kind == "git":
        digest = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def verify(repo: str, revision: str, dest: Path, files: list[str] | None = None) -> None:
    """Compare every downloaded file with its published size and checksum; stop if any differ."""
    from huggingface_hub import HfApi

    bad, count = [], 0
    for item in HfApi().model_info(repo, revision=revision, files_metadata=True).siblings:
        if files and not any(fnmatch.fnmatch(item.rfilename, f) for f in files):
            continue
        count += 1
        path = dest / item.rfilename
        kind, expected = ("sha256", item.lfs.sha256) if item.lfs else ("git", item.blob_id)
        if not path.exists():
            bad.append(f"{path}: missing")
        elif path.stat().st_size != item.size:
            bad.append(f"{path}: {path.stat().st_size} bytes, expected {item.size}")
        elif file_digest(path, kind) != expected:
            bad.append(f"{path}: checksum does not match")
    if bad or not count:
        raise SystemExit("Download check failed:\n  " + "\n  ".join(bad or ["no files found"]))
    print(f"  checked {count} files: sizes and checksums match")


def download(repo: str, revision: str, dest: Path, files: list[str] | None = None) -> None:
    from huggingface_hub import snapshot_download

    print(f"Downloading {repo} -> {dest.relative_to(PROJECT)}")
    started = time.perf_counter()
    snapshot_download(repo_id=repo, revision=revision, local_dir=str(dest), allow_patterns=files)
    print(f"  done in {time.perf_counter() - started:.0f} s, {gb(folder_size(dest))} on disk")
    verify(repo, revision, dest, files)


def download_speech() -> None:
    for repo, revision, dest, _ in SPEECH_MODELS:
        download(repo, revision, dest)


def make_convert_env() -> Path:
    python = CONVERT_VENV / "bin" / "python"
    if not python.exists():
        print("Creating the temporary conversion environment in build-tmp/convert-venv")
        run(["uv", "venv", "--python", "3.12", str(CONVERT_VENV)])
        run(["uv", "pip", "install", "--python", str(python), "--index-url", TORCH_CPU_INDEX, "torch"])
        run(["uv", "pip", "install", "--python", str(python), *CONVERT_PACKAGES])
    out = subprocess.run([str(python), "-c",
                          "import torch, transformers, ctranslate2;"
                          "print(torch.__version__, transformers.__version__, ctranslate2.__version__,"
                          " torch.cuda.is_available())"],
                         capture_output=True, text=True, check=True)
    torch_v, tf_v, ct2_v, cuda = out.stdout.split()
    print(f"  torch {torch_v}, transformers {tf_v}, ctranslate2 {ct2_v}, CUDA build: {cuda}")
    major, minor, patch = (int(x) for x in ct2_v.split(".")[:3])
    if (major, minor, patch) < (4, 9, 4):
        raise SystemExit("ctranslate2 4.9.4 or later is required for conversion.")
    return CONVERT_VENV / "bin" / "ct2-transformers-converter"


def convert_translation() -> None:
    converter = make_convert_env()
    for repo, revision, dest, _ in TRANSLATION_MODELS:
        original = ORIGINALS / repo.split("/")[1]
        download(repo, revision, original, TRANSLATION_FILES)
        if dest.exists():
            print(f"  {dest.relative_to(PROJECT)} exists; replacing it")
            shutil.rmtree(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        run([str(converter), "--model", str(original), "--output_dir", str(dest),
             "--quantization", "int8", "--copy_files", "spiece.model"])
        print(f"  converted in {time.perf_counter() - started:.0f} s, {gb(folder_size(dest))} on disk")


def check_translation() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from try_speech import Translator  # sets offline mode: no network from here on

    started = time.perf_counter()
    translator = Translator()
    print(f"Loaded both translation models in {time.perf_counter() - started:.1f} s\n")
    for source, sentences in KNOWN_SENTENCES.items():
        print("Bengali -> English" if source == "bn" else "English -> Bengali")
        for sentence in sentences:
            started = time.perf_counter()
            result = translator.translate(sentence, source)
            print(f"  {sentence}\n    -> {result}   ({time.perf_counter() - started:.2f} s)")
        print()


def show_temp() -> None:
    if not TMP.exists():
        print("No temporary files (build-tmp/ does not exist).")
        return
    print(f"Temporary files in {TMP.relative_to(PROJECT)}/ ({gb(folder_size(TMP))} in total):")
    for child in sorted(TMP.iterdir()):
        print(f"  {child.relative_to(PROJECT)}  {gb(folder_size(child))}")
        if child == ORIGINALS:
            for model in sorted(child.iterdir()):
                print(f"    {model.name}  {gb(folder_size(model))}")
    print("\nKept (needed by the app):")
    for _, _, dest, _ in SPEECH_MODELS + TRANSLATION_MODELS:
        print(f"  {dest.relative_to(PROJECT)}  {gb(folder_size(dest))}")


def cleanup(confirmed: bool) -> None:
    if not confirmed:
        raise SystemExit("Refusing to delete without --yes. Run show-temp first to see what would go.")
    if TMP.exists():
        size = folder_size(TMP)
        shutil.rmtree(TMP)
        print(f"Deleted build-tmp/ ({gb(size)}).")
    else:
        print("Nothing to delete.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["plan", "download-speech", "convert-translation", "check-translation",
                                    "show-temp", "cleanup", "all"])
    p.add_argument("--yes", action="store_true", help="confirm cleanup")
    args = p.parse_args()
    if args.step == "plan":
        plan()
    elif args.step == "download-speech":
        download_speech()
    elif args.step == "convert-translation":
        convert_translation()
    elif args.step == "check-translation":
        check_translation()
    elif args.step == "show-temp":
        show_temp()
    elif args.step == "cleanup":
        cleanup(args.yes)
    elif args.step == "all":
        download_speech()
        convert_translation()
        check_translation()
        show_temp()


if __name__ == "__main__":
    main()
