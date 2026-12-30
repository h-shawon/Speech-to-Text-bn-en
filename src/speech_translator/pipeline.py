"""Connects recording, speech and translation. Each works in its own thread.

    recorders --> speech queue --> speech thread --> text queue --> translation thread

Everything that happens is reported by calling `on_event` with one of the event classes below. It is called
from the worker threads, so a window must pass events on through a Qt signal.
"""

from __future__ import annotations

import datetime as dt
import itertools
import logging
import queue
import threading
from collections.abc import Callable
from dataclasses import dataclass, replace

from .audio import Device, Recorder
from .models import ModelProblem
from .segmenter import Segment
from .sentences import add_breaks, match_pauses
from .transcriber import choose_language, choose_short_language, load_transcriber
from .translator import Translator

log = logging.getLogger(__name__)

SHORT = 4.0  # seconds: the detector is unreliable below this, so both models write the piece down
UNSURE = -0.6  # an English text less sure than this may be Bengali. Real English was above -0.53, Bengali below -0.83


@dataclass(frozen=True)
class Line:
    """One piece of speech. Sent when its text is ready, and again, with the same id, when it is translated."""

    id: int
    label: str
    spoken_at: dt.datetime | None
    seconds: float
    language: str | None = None
    text: str = ""  # empty if no words were recognised
    translation: str | None = None  # None until it is ready
    problem: str | None = None  # why there is no text or no translation


@dataclass(frozen=True)
class Ready:
    """A part has loaded: "speech" or "translation". `note` is something the user should know."""

    part: str
    note: str | None = None


@dataclass(frozen=True)
class Failed:
    """A part cannot be used: "speech" or "translation"."""

    part: str
    problem: str


@dataclass(frozen=True)
class Waiting:
    """How many pieces of speech are waiting for text or translation."""

    count: int


@dataclass(frozen=True)
class Finished:
    """Recording has stopped and everything recorded has been dealt with."""


Event = Line | Ready | Failed | Waiting | Finished

_END = object()  # goes through both queues after the last segment of a recording
_RETRY = object()  # asks the translation thread to load its models, if needed, and translate what missed out
_QUIT = object()


class Pipeline:
    """Call start() once, then listen() and stop() as often as needed, then close().

    The models stay in memory between recordings.
    """

    def __init__(self, on_event: Callable[[Event], None], language: str = "detect",
                 load_speech: Callable = load_transcriber, load_translation: Callable = Translator,
                 translate: bool = True) -> None:
        self.language = language  # "bn", "en" or "detect"; may be changed at any time
        self.translate = translate  # change it with set_translate()
        self.forget_up_to = 0  # lines up to this id need no translation any more
        self.recorders: list[Recorder] = []
        self._on_event = on_event
        self._load_speech, self._load_translation = load_speech, load_translation
        self._speech_queue: queue.Queue = queue.Queue()
        self._text_queue: queue.Queue = queue.Queue()
        self._ids = itertools.count(1)
        self._previous: dict[str, str] = {}  # the last language heard from each source
        self._untranslated: list[Line] = []  # used only by the translation thread
        self._tried_loading = False  # the translation models; also only used there
        self._skip = threading.Event()  # set when closing without finishing the queue
        self._waiting = 0
        self._waiting_lock = threading.Lock()
        self._idle = threading.Event()  # set while nothing is being recorded or worked on
        self._idle.set()
        self._stopping: threading.Thread | None = None
        self._threads = [threading.Thread(target=self._speech_work, name="speech", daemon=True),
                         threading.Thread(target=self._translation_work, name="translation", daemon=True)]

    def start(self) -> None:
        """Load the models in the background."""
        for thread in self._threads:
            thread.start()

    def listen(self, devices: dict[str, Device]) -> None:
        """Start recording, for example {YOU: microphone, OTHERS: computer_audio}.

        This may be called before the models are ready: speech waits in the queue until they are.
        """
        if not self._idle.is_set():
            raise RuntimeError("already listening, or still finishing")
        self.recorders = [Recorder(label, device, self.submit) for label, device in devices.items()]
        self._idle.clear()
        self._stopping = None
        for recorder in self.recorders:
            recorder.start()

    def submit(self, segment: Segment) -> None:
        """Add a piece of speech. Recorders call this. Nothing is ever dropped from the queue."""
        self._idle.clear()
        self._change_waiting(+1)
        self._speech_queue.put(segment)

    def stop(self) -> None:
        """Stop recording and then finish the queue. Returns at once; Finished is sent when it is done."""
        if self._stopping or self._idle.is_set():
            return
        stopping = threading.Thread(target=self._stop_recording, name="stop", daemon=True)
        self._stopping = stopping
        stopping.start()

    def wait(self, timeout: float | None = None) -> bool:
        """Wait until everything is finished. Not for use in the window's thread."""
        return self._idle.wait(timeout)

    def retry_translation(self) -> None:
        """Load the translation models again, and translate the lines that missed out."""
        self._text_queue.put(_RETRY)

    def set_translate(self, on: bool) -> None:
        """Switch translation on or off. The models are first loaded when it is needed.

        Switching it on also translates the lines written down while it was off.
        """
        self.translate = on
        if on:
            self._text_queue.put(_RETRY)

    def close(self, timeout: float | None = None, finish: bool = True) -> bool:
        """Stop and end the threads. The queue is finished first, unless `finish` is False.

        Returns whether every thread ended. Each is given `timeout` seconds.
        """
        if not finish:
            self._skip.set()
        self.stop()
        stopping = self._stopping  # the translation thread clears this when it has finished
        if stopping:
            stopping.join(timeout)
        self._speech_queue.put(_QUIT)
        for thread in self._threads:
            if thread.is_alive():
                thread.join(timeout)
        return not any(t.is_alive() for t in (*self._threads, *([stopping] if stopping else [])))

    # ------------------------------------------------------------ inside the threads

    def _send(self, event: Event) -> None:
        try:
            self._on_event(event)
        except Exception:  # noqa: BLE001 - a fault in the display must not stop the work
            log.exception("could not report %s", type(event).__name__)

    def _change_waiting(self, by: int) -> None:
        with self._waiting_lock:
            self._waiting += by
            self._send(Waiting(self._waiting))

    def _stop_recording(self) -> None:
        for recorder in self.recorders:
            recorder.stop()  # passes on speech in progress, so _END comes after it
        self._speech_queue.put(_END)

    @staticmethod
    def _load(load: Callable) -> tuple[object | None, str | None]:
        try:
            return load(), None
        except ModelProblem as exc:
            return None, str(exc)
        except Exception:  # noqa: BLE001 - reported to the user
            log.exception("could not load a model")
            return None, "The model could not be loaded. Its files may be damaged, or memory may be full."

    def _speech_work(self) -> None:
        speech, problem = self._load(self._load_speech)
        self._send(Failed("speech", problem) if problem else Ready("speech", getattr(speech, "note", None)))
        while True:
            item = self._speech_queue.get()
            if item is _END or item is _QUIT:
                self._text_queue.put(item)
                if item is _QUIT:
                    return
                continue
            if self._skip.is_set():
                self._change_waiting(-1)
                continue
            line = Line(next(self._ids), item.label, item.spoken_at, item.seconds)
            if speech is None:
                line = replace(line, problem="There is no speech model, so this was not written down.")
            else:
                try:
                    language, text = self._write_down(speech, item)
                    line = replace(line, language=language, text=text)
                except Exception:  # noqa: BLE001 - one bad piece must not stop the rest
                    log.exception("could not transcribe")
                    line = replace(line, problem="This could not be written down, because the speech model failed.")
            self._send(line)
            if line.text:
                self._text_queue.put(line)  # still waiting, now for its translation
            else:
                self._change_waiting(-1)

    def _write_down(self, speech, segment: Segment) -> tuple[str, str]:
        language = self.language
        if language == "detect":
            scores, previous = speech.detect(segment.audio), self._previous.get(segment.label)
            if segment.seconds < SHORT:
                bengali, english = (speech.transcribe(segment.audio, each) for each in ("bn", "en"))
                language = choose_short_language(*scores, bengali, english, previous)
                result = bengali if language == "bn" else english
            else:
                language = choose_language(*scores, previous)
                result = speech.transcribe(segment.audio, language)
                if language == "en" and result.confidence < UNSURE:
                    # Bengali full of foreign names can be taken for English, and the text is then invented.
                    bengali = speech.transcribe(segment.audio, "bn")
                    language = choose_short_language(*scores, bengali, result, previous)
                    result = bengali if language == "bn" else result
        else:
            result = speech.transcribe(segment.audio, language)
        if not result.text:
            return language, ""
        self._previous[segment.label] = language
        if language != "bn":
            return language, result.text
        # The model writes almost no punctuation, and translation loses sentences without it.
        gaps = None
        if segment.pauses:
            words = speech.time_words(segment.audio, result)
            gaps = match_pauses(words, segment.pauses) if words else None
        return language, add_breaks(result.text, gaps, at_end=segment.at_pause)

    def _translation_work(self) -> None:
        translator = self._load_translator() if self.translate else None
        while True:
            item = self._text_queue.get()
            if item is _QUIT:
                return
            if item is _END:
                self._stopping = None
                self._idle.set()
                self._send(Finished())
            elif self._skip.is_set():
                if item is not _RETRY:
                    self._change_waiting(-1)
            elif item is _RETRY:
                if not self.translate:
                    continue  # switched off again already
                if translator is None:
                    translator = self._load_translator()
                else:
                    self._send(Ready("translation"))
                missed, self._untranslated = self._untranslated, []
                for line in missed:
                    self._translate(translator, line)
            else:
                self._translate(translator, item)
                self._change_waiting(-1)

    def _load_translator(self):
        self._tried_loading = True
        translator, problem = self._load(self._load_translation)
        self._send(Failed("translation", problem) if problem else Ready("translation"))
        return translator

    def _translate(self, translator, line: Line) -> None:
        if self._skip.is_set() or line.id <= self.forget_up_to:
            return
        if not self.translate or not self._tried_loading:  # off, or just switched on: _RETRY will come
            self._untranslated.append(line)
            return
        try:
            if translator is None:
                raise ModelProblem("there is no translation model.")
            line = replace(line, translation=translator.translate(line.text, line.language), problem=None)
        except Exception as exc:  # noqa: BLE001 - the original text is still useful
            reason = str(exc)
            if not isinstance(exc, ModelProblem):
                log.exception("could not translate")
                reason = "the translation model failed."
            line = replace(line, problem=f"Not translated: {reason}")
            self._untranslated.append(line)
        self._send(line)
