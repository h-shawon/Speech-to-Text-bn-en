"""Recorder and device rules, with a made-up sound system. These do not prove that real devices work."""

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from speech_translator import audio
from speech_translator.audio import AudioProblem, Device, Recorder, find_device
from speech_translator.segmenter import Segmenter


class FakeStream:
    def __init__(self, mic):
        self.mic = mic

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.mic.closed = True

    def record(self, numframes):
        if self.mic.stalled:
            threading.Event().wait()  # like SoundCard when no audio arrives
        time.sleep(0.002)
        return np.full((numframes, 1), 0.5, dtype=np.float32)


class FakeMic:
    def __init__(self, id, name, isloopback=False, stalled=False):
        self.id, self.name, self.isloopback, self.stalled, self.closed = id, name, isloopback, stalled, False

    def recorder(self, **kwargs):
        assert kwargs["samplerate"] == 16000 and kwargs["channels"] == 1
        return FakeStream(self)


@pytest.fixture
def system(monkeypatch):
    mics = [FakeMic("mic1", "Webcam"), FakeMic("mic2", "Headset"), FakeMic("spk.monitor", "Monitor of Speakers", True)]
    fake = SimpleNamespace(mics=mics, mic="mic2", all_microphones=lambda include_loopback: list(mics),
                           default_speaker=lambda: SimpleNamespace(id="spk"),
                           default_microphone=lambda: SimpleNamespace(id=fake.mic))
    monkeypatch.setattr(audio, "_soundcard", lambda: fake)
    return fake


def loud(window):
    return 1.0 if np.abs(window).max() > 0.1 else 0.0


def recorder(device, got):
    return Recorder("You", device, got.append, Segmenter("You", loud))


def wait_for(condition, seconds=3):
    end = time.monotonic() + seconds
    while not condition() and time.monotonic() < end:
        time.sleep(0.01)
    assert condition()


def test_find_default_and_named_devices(system):
    assert find_device(False).id == "mic2"
    assert find_device(True).id == "spk.monitor"
    assert find_device(False, "webcam").id == "mic1"
    with pytest.raises(AudioProblem, match="speaker"):
        find_device(True, "webcam")


def test_computer_audio_is_never_used_as_the_microphone(system):
    system.mic = "spk.monitor"  # what the system reports when there is no microphone
    with pytest.raises(AudioProblem):
        find_device(False)
    del system.mics[:2]
    with pytest.raises(AudioProblem, match="No microphone"):
        find_device(False)


def test_stop_passes_on_speech_in_progress_with_its_clock_time(system):
    got = []
    r = recorder(find_device(False), got)
    r.start()
    wait_for(lambda: r.recorded > 1)
    assert r.take_level() == 0.5 and r.speaking
    r.stop()
    assert len(got) == 1 and got[0].label == "You" and got[0].spoken_at is not None
    assert r.problem is None and system.mics[1].closed


def test_unplugging_stops_with_a_plain_message(system):
    got = []
    r = recorder(find_device(False), got)
    r.start()
    wait_for(lambda: r.recorded > 1)
    del system.mics[1]
    wait_for(lambda: r.problem)
    assert r.problem == "Headset was disconnected."
    assert got  # what was said before it was unplugged is kept
    r.stop()


def test_missing_device_is_reported(system):
    r = recorder(Device("gone", "Old headset"), [])
    r.start()
    wait_for(lambda: r.problem)
    assert "no longer connected" in r.problem


def test_stop_returns_when_the_device_sends_nothing(system, monkeypatch):
    monkeypatch.setattr(audio, "NO_DATA_AFTER", 0.1)
    system.mics[1].stalled = True
    r = recorder(find_device(False), [])
    r.start()
    wait_for(lambda: r.problem)
    assert "No sound data" in r.problem
    began = time.monotonic()
    r.stop()
    assert time.monotonic() - began < 3


def test_a_saved_device_is_found_by_id_or_explained(system):
    assert audio.saved_device(False, "mic1", "Webcam").name == "Webcam"
    assert audio.saved_device(False).name == "Headset"  # none chosen: the default
    with pytest.raises(AudioProblem, match="Old mic, is not connected"):
        audio.saved_device(False, "gone", "Old mic")
    with pytest.raises(AudioProblem):
        audio.saved_device(True, "mic1", "Webcam")  # a microphone must never be used as computer audio
