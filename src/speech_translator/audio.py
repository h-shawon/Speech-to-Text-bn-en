"""Finds audio devices, and records each source in its own thread.

The microphone and computer audio are always recorded separately and never mixed.
Audio stays in memory: nothing here writes to disk or uses the network.
"""

from __future__ import annotations

import datetime as dt
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from .segmenter import SAMPLE_RATE, Segment, Segmenter

log = logging.getLogger(__name__)

YOU = "You"  # the microphone
OTHERS = "Others"  # computer audio
BLOCK = 1536  # samples read at a time (96 ms)
CHECK_EVERY = 0.5  # seconds between checks that the device is still there
NO_DATA_AFTER = 3.0  # seconds without any audio before saying so


class AudioProblem(Exception):
    """Something the user should know about, in plain words."""


@dataclass(frozen=True)
class Device:
    id: str
    name: str
    computer_audio: bool = False


def _soundcard():
    try:
        import soundcard  # connects to the sound system as soon as it is imported
    except Exception as exc:
        raise AudioProblem("The sound system is not running, so nothing can be recorded.") from exc
    return soundcard


def list_devices() -> list[Device]:
    """Every microphone, and the computer audio of every speaker."""
    found = []
    for mic in _soundcard().all_microphones(include_loopback=True):
        try:
            found.append(Device(mic.id, mic.name, mic.isloopback))
        except IndexError:  # unplugged between listing it and asking about it
            continue
    return found


def _default_id(computer_audio: bool) -> str | None:
    try:
        if computer_audio:
            # SoundCard names the computer audio source after the speaker, plus ".monitor".
            return _soundcard().default_speaker().id + ".monitor"
        return _soundcard().default_microphone().id
    except (IndexError, TypeError):  # there is no such device
        return None


def find_device(computer_audio: bool, name: str | None = None) -> Device:
    """The default device, or the first whose name contains `name`."""
    kind = "speaker" if computer_audio else "microphone"
    devices = [d for d in list_devices() if d.computer_audio == computer_audio]
    if not devices:
        raise AudioProblem(f"No {kind} was found. Plug one in or check the sound settings.")
    if name:
        for device in devices:
            if name.lower() in device.name.lower():
                return device
        raise AudioProblem(f"No {kind} has '{name}' in its name.")
    # With no microphone, the system default can be computer audio. Never use that as the microphone.
    default = _default_id(computer_audio)
    for device in devices:
        if device.id == default:
            return device
    raise AudioProblem(f"No default {kind} is set. Choose one in the sound settings, or by name.")


def saved_device(computer_audio: bool, id: str | None = None, name: str | None = None) -> Device:
    """The device the user chose before, or the default if they chose none."""
    if not id:
        return find_device(computer_audio)
    for device in list_devices():
        if device.id == id and device.computer_audio == computer_audio:
            return device
    kind = "speaker" if computer_audio else "microphone"
    raise AudioProblem(f"Your chosen {kind}, {name or id}, is not connected. Plug it in, or choose another in Settings.")


class Recorder:
    """Records one source in its own thread and passes each speech segment to `on_segment`.

    `on_segment` is called from the recording thread, so it must be quick: put the segment in a queue.
    """

    def __init__(self, label: str, device: Device, on_segment: Callable[[Segment], None],
                 segmenter: Segmenter | None = None) -> None:
        self.label = label
        self.device = device
        self.recorded = 0.0  # seconds of audio received
        self.running_for = 0.0  # seconds that passed on the clock meanwhile
        self._on_segment = on_segment
        self._segmenter = segmenter or Segmenter(label)
        self._origin: dt.datetime | None = None  # clock time of the first sample
        self._level = 0.0
        self._error: str | None = None
        self._last_data = time.monotonic()
        self._stop = threading.Event()
        self._lock = threading.Lock()  # held while using the segmenter
        self._finished = False
        self._thread = threading.Thread(target=self._run, name=f"record-{label}", daemon=True)

    def start(self) -> None:
        self._last_data = time.monotonic()
        self._thread.start()

    def stop(self) -> None:
        """Stop recording and pass on any speech in progress."""
        self._stop.set()
        # SoundCard waits for ever if a device goes quiet, so do not wait for ever in turn.
        if self._thread.is_alive():
            self._thread.join(timeout=2)
        self._finish()

    def take_level(self) -> float:
        """The loudest sample, from 0 to 1, since this was last called."""
        level, self._level = self._level, 0.0
        return level

    @property
    def speaking(self) -> bool:
        return self._segmenter.speaking

    @property
    def ignored(self) -> int:
        return self._segmenter.ignored

    @property
    def problem(self) -> str | None:
        """What is wrong, in plain words, or None."""
        if self._error:
            return self._error
        if not self._stop.is_set() and time.monotonic() - self._last_data > NO_DATA_AFTER:
            return f"No sound data is arriving from {self.device.name}."
        return None

    def _run(self) -> None:
        try:
            self._record()
        except AudioProblem as exc:
            self._error = str(exc)
        except Exception:  # noqa: BLE001 - the thread must not die silently
            log.exception("recording stopped")
            self._error = f"Recording from {self.device.name} stopped unexpectedly. Stop, then start again."
        finally:
            self._finish()

    def _record(self) -> None:
        sc = _soundcard()
        source = next((m for m in sc.all_microphones(include_loopback=True) if m.id == self.device.id), None)
        if source is None:
            raise AudioProblem(f"{self.device.name} is no longer connected.")
        with source.recorder(samplerate=SAMPLE_RATE, channels=1, blocksize=BLOCK) as stream:
            started = None
            next_check = 0.0
            while not self._stop.is_set():
                block = stream.record(numframes=BLOCK)[:, 0]
                now = time.monotonic()
                if now >= next_check:
                    self._check_connected(sc)
                    next_check = now + CHECK_EVERY
                length = len(block) / SAMPLE_RATE
                if started is None:
                    started = now - length
                    self._origin = dt.datetime.now() - dt.timedelta(seconds=length)
                self._last_data = now
                self.recorded += length
                self.running_for = now - started
                self._level = max(self._level, float(np.abs(block).max()))
                with self._lock:
                    if self._finished:  # stop() gave up waiting and has already finished
                        return
                    self._pass_on(self._segmenter.feed(block))

    def _check_connected(self, sc) -> None:
        # When a device disappears, the sound system silently moves the recording to another one. Computer
        # audio could then become the microphone under the wrong label, so stop instead.
        if all(m.id != self.device.id for m in sc.all_microphones(include_loopback=True)):
            raise AudioProblem(f"{self.device.name} was disconnected.")

    def _pass_on(self, segments: list[Segment]) -> None:
        for segment in segments:
            clock = self._origin + dt.timedelta(seconds=segment.start) if self._origin else None
            self._on_segment(replace(segment, spoken_at=clock))

    def _finish(self) -> None:
        with self._lock:
            if not self._finished:
                self._finished = True
                self._pass_on(self._segmenter.flush())
