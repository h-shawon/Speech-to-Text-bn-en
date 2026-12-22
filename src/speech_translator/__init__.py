"""Local Bengali and English speech to text, with translation."""

import os

# The app never uses the internet. These must be set before the libraries are imported.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["ORT_DISABLE_TELEMETRY"] = "1"  # onnxruntime otherwise sends usage reports to Microsoft

__version__ = "0.1.0"
