"""The app must not open network connections. onnxruntime did, about its own use, until this was turned off."""

import subprocess
import sys

import pytest

WATCH = """
import glob, os, sys, time
import numpy as np
from speech_translator.segmenter import SpeechDetector

if sys.argv[1] == "reports on":  # shows that this test can see a connection
    os.environ["ORT_DISABLE_TELEMETRY"] = "0"

def connections():
    own = set()
    for path in glob.glob("/proc/self/fd/*"):
        try:
            own.add(os.readlink(path))
        except OSError:
            pass
    found = set()
    for kind in ("tcp", "tcp6", "udp", "udp6"):
        with open(f"/proc/net/{kind}") as table:
            for line in table.readlines()[1:]:
                fields = line.split()
                if f"socket:[{fields[9]}]" in own:
                    found.add((kind, fields[2]))
    return found

detector = SpeechDetector()
started, seen = time.monotonic(), set()
while time.monotonic() - started < 15 and not seen:
    detector(np.zeros(512, dtype=np.float32))
    seen |= connections()
    time.sleep(0.02)
print(seen or "none", round(time.monotonic() - started, 1))
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_the_voice_detector_opens_no_connections():
    result = subprocess.run([sys.executable, "-c", WATCH, "as the app runs"], capture_output=True, text=True,
                            timeout=60, check=True)
    assert result.stdout.startswith("none"), result.stdout
