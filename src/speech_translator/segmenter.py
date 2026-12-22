"""Finds speech in a stream of audio and cuts it into segments at pauses.

Use one Segmenter per audio source. It keeps audio in memory only.
"""

from __future__ import annotations

import datetime as dt
import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

SAMPLE_RATE = 16000
WINDOW = 512  # samples the voice detector reads at a time (32 ms)
CONTEXT = 64  # samples of the previous window it also needs

SPEECH_ON = 0.5  # a score at or above this starts (or resumes) speech
SPEECH_OFF = 0.35  # a score below this starts a pause; in between, nothing changes
END_SILENCE = 0.6  # seconds of silence that end a segment
MAX_SEGMENT = 12.0  # seconds; long Bengali clips can be cut short by the speech model
PADDING = 0.2  # seconds kept before the speech starts and after it ends
MIN_SPEECH = 0.3  # seconds; anything shorter is dropped
QUIET = 0.1  # a score below this is clearly not speech
FORGET_AFTER = 1.0  # seconds of clear quiet after which the detector starts afresh
SHORT_PAUSE = 0.1  # at the length limit, a pause this long is a good enough place to stop
CUT_RANGE = (8.0, 11.5)  # at the length limit, look for the best place to cut between these times


def _windows(seconds: float) -> int:
    return math.ceil(seconds * SAMPLE_RATE / WINDOW)


@dataclass(frozen=True)
class Segment:
    label: str
    audio: np.ndarray  # 16 kHz, one channel, float32
    start: float  # seconds since this source started
    end: float
    at_pause: bool = True  # False if it was cut at the length limit while the person was still speaking
    spoken_at: dt.datetime | None = None  # clock time of the start
    pauses: tuple[tuple[float, float], ...] = ()  # short silences inside it, in seconds from its start

    @property
    def seconds(self) -> float:
        return len(self.audio) / SAMPLE_RATE


def find_pauses(scores: list[float]) -> tuple[tuple[float, float], ...]:
    """Silences of at least SHORT_PAUSE with speech on both sides, from the detector's scores."""
    pauses, spoken, start = [], False, None
    for i, score in enumerate(scores):
        if score >= SPEECH_ON:
            if start is not None and i - start >= _windows(SHORT_PAUSE):
                pauses.append((start * WINDOW / SAMPLE_RATE, i * WINDOW / SAMPLE_RATE))
            spoken, start = True, None
        elif score < SPEECH_OFF and spoken and start is None:
            start = i
    return tuple(pauses)


class SpeechDetector:
    """Silero voice detection from faster-whisper, run on a live stream.

    faster-whisper's own functions expect a whole recording and forget everything between calls, so this
    runs the same model one window at a time and carries its memory forward.

    That memory drifts during long silences, and then the detector can miss a soft first syllable: in tests
    it was up to 0.5 seconds late. So it is cleared after each second of clear quiet.
    """

    def __init__(self) -> None:
        from faster_whisper.vad import get_vad_model

        self._session = get_vad_model().session
        self._forget()

    def _forget(self) -> None:
        self._quiet = 0  # windows of clear quiet in a row
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._context = np.zeros(CONTEXT, dtype=np.float32)  # the end of the previous window

    def __call__(self, window: np.ndarray) -> float:
        """The chance, from 0 to 1, that this window contains speech."""
        x = np.concatenate([self._context, window])[None, :]
        score, self._h, self._c = self._session.run(None, {"input": x, "h": self._h, "c": self._c})
        self._context = window[-CONTEXT:]
        self._quiet = self._quiet + 1 if score[0] < QUIET else 0
        if self._quiet >= _windows(FORGET_AFTER):
            self._forget()
        return float(score[0])


class Segmenter:
    def __init__(self, label: str, detector: Callable[[np.ndarray], float] | None = None) -> None:
        self.label = label
        self.ignored = 0  # sounds dropped for being shorter than MIN_SPEECH
        self._detector = detector or SpeechDetector()
        self._pending = np.zeros(0, dtype=np.float32)  # less than one window, waiting for more
        self._count = 0  # windows seen so far
        self._before: deque[np.ndarray] = deque(maxlen=_windows(PADDING))
        self._reset()

    def _reset(self) -> None:
        self._audio: list[np.ndarray] = []
        self._scores: list[float] = []
        self._first = 0  # position of self._audio[0], in windows
        self._speech_from: int | None = None  # None while nobody is speaking
        self._pause_from: int | None = None
        self._continues = False  # this segment carries on from one cut at the length limit

    @property
    def speaking(self) -> bool:
        return self._speech_from is not None

    def feed(self, audio: np.ndarray) -> list[Segment]:
        """Add audio of any length. Returns the segments that it completes."""
        data = np.concatenate([self._pending, audio.astype(np.float32, copy=False)])
        whole = len(data) // WINDOW * WINDOW
        self._pending = data[whole:]
        done = []
        for i in range(0, whole, WINDOW):
            segment = self._step(data[i : i + WINDOW])
            if segment:
                done.append(segment)
        return done

    def flush(self) -> list[Segment]:
        """Finish now, for example when the user presses Stop. Returns any speech in progress."""
        done = []
        if len(self._pending):  # fill up the last window, so the final sounds are kept
            done = self.feed(np.zeros(WINDOW - len(self._pending), dtype=np.float32))
        if self.speaking:
            segment = self._finish(self._count if self._pause_from is None else self._pause_from)
            if segment:
                done.append(segment)
        return done

    def _step(self, window: np.ndarray) -> Segment | None:
        score = self._detector(window)
        here = self._count
        self._count += 1

        if not self.speaking:
            if score < SPEECH_ON:
                self._before.append(window)
                return None
            self._audio = [*self._before, window]
            self._scores = [0.0] * len(self._before) + [score]
            self._first = here - len(self._before)
            self._speech_from = here
            self._before.clear()
            return None

        self._audio.append(window)
        self._scores.append(score)
        if score >= SPEECH_ON:
            self._pause_from = None
        elif score < SPEECH_OFF and self._pause_from is None:
            self._pause_from = here

        pause = 0 if self._pause_from is None else self._count - self._pause_from
        if pause >= _windows(END_SILENCE):
            return self._finish(self._pause_from)
        if len(self._audio) >= int(MAX_SEGMENT * SAMPLE_RATE / WINDOW):
            return self._finish(self._pause_from) if pause >= _windows(SHORT_PAUSE) else self._cut()
        return None

    def _make(self, windows: list[np.ndarray], at_pause: bool) -> Segment:
        start = self._first * WINDOW / SAMPLE_RATE
        audio = np.concatenate(windows)
        return Segment(self.label, audio, start, start + len(audio) / SAMPLE_RATE, at_pause,
                       pauses=find_pauses(self._scores[: len(windows)]))

    def _finish(self, speech_end: int) -> Segment | None:
        """End the segment. speech_end is the first window after the speech."""
        long_enough = (speech_end - self._speech_from) * WINDOW >= MIN_SPEECH * SAMPLE_RATE
        keep = speech_end - self._first + _windows(PADDING)
        segment = None
        if long_enough or self._continues:  # the end of a longer sentence is never dropped
            segment = self._make(self._audio[:keep], at_pause=True)
            self._before.extend(self._audio[keep:])  # not the part already used: segments never overlap
        else:
            self.ignored += 1
            self._before.extend(self._audio)
        self._reset()
        return segment

    def _cut(self) -> Segment:
        """Length limit reached in the middle of speech: cut at the quietest place and carry on.

        Nothing is lost or repeated: the next segment starts exactly where this one ends.
        """
        low, high = (int(s * SAMPLE_RATE / WINDOW) for s in CUT_RANGE)

        def smooth(values: list[float]) -> np.ndarray:  # over three windows, about 0.1 s
            return np.convolve(values, np.ones(3) / 3, mode="same")[low:high]

        scores = smooth(self._scores)
        if scores.min() >= SPEECH_ON:  # no pause at all, so use the quietest sound instead
            scores = smooth([float(np.mean(w * w)) for w in self._audio])
        cut = low + int(np.argmin(scores))
        segment = self._make(self._audio[:cut], at_pause=False)
        self._audio, self._scores = self._audio[cut:], self._scores[cut:]
        self._first += cut
        self._speech_from = self._first
        self._continues = True
        return segment
