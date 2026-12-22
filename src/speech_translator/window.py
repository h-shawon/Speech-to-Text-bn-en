"""The window. Audio, speech and translation run in worker threads and reach it only through Qt signals."""

from __future__ import annotations

import datetime as dt
import logging
import math
import threading
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from PySide6.QtCore import QMimeData, QRectF, QSize, QStandardPaths, Qt, QTimer, Signal
from PySide6.QtGui import (
    QFont, QGuiApplication, QKeySequence, QPainter, QPalette, QShortcut, QTextBlockFormat, QTextCharFormat,
    QTextCursor,
)
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QFrame, QHBoxLayout, QLabel,
    QMessageBox, QProgressBar, QPushButton, QSplitter, QTextEdit, QVBoxLayout, QWidget,
)

from .audio import OTHERS, YOU, AudioProblem, Device, list_devices, saved_device
from .config import Settings
from .pipeline import Event, Failed, Finished, Line, Pipeline, Ready, Waiting

log = logging.getLogger(__name__)

SOURCES = [("Both", "both"), ("Microphone", "mic"), ("Computer audio", "computer")]
LANGUAGES = [("Detect", "detect"), ("Bengali", "bn"), ("English", "en")]
NO_WORDS = "(no words recognised)"
NOTHING = "–"  # the translation of a line without words
TRANSLATING = "Translating..."
TYPE_EVERY = 40  # milliseconds between the words of new text
CLOSE_WITHIN = 30  # seconds given to each thread when closing. Loading a model cannot be interrupted

# What the window is doing.
IDLE, STARTING, LISTENING, FINISHING, CLOSING = "idle", "starting", "listening", "finishing", "closing"


def level_percent(level: float) -> int:
    """A sound level from 0 to 1 as a bar length. Hearing is not linear, so this uses decibels: -60 dB is empty."""
    return round(max(0.0, min(1.0, 1 + math.log10(max(level, 1e-6)) / 3)) * 100)


def reading_font() -> QFont:
    """The normal font, with Noto Sans Bengali for Bengali letters, a little larger for reading."""
    font = QFont(QGuiApplication.font())
    font.setFamilies([*font.families(), "Noto Sans Bengali"])
    font.setPointSizeF(max(font.pointSizeF(), 10) * 1.15)
    return font


def who(line: Line) -> str:
    return f"{line.spoken_at:%H:%M}  {line.label}" if line.spoken_at else line.label


def original(line: Line) -> str:
    return line.text or line.problem or NO_WORDS


def translation(line: Line) -> str:
    if not line.text:
        return ""
    return line.translation or line.problem or TRANSLATING


def as_text(lines: list[Line], translated: bool = True) -> str:
    """Lines as they are saved: when, who, the original and, if wanted, its translation."""
    blocks = ["\n".join(part for part in (who(line), original(line), translated and translation(line)) if part)
              for line in lines]
    return "\n\n".join(blocks) + "\n"


class Switch(QCheckBox):
    """A check box drawn as an on/off switch."""

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt's name
        text = self.fontMetrics().size(Qt.TextFlag.TextShowMnemonic, self.text())
        return QSize(self._track().width() + 8 + text.width() + 4, max(text.height(), self._track().height()) + 6)

    minimumSizeHint = sizeHint  # noqa: N815

    def hitButton(self, pos) -> bool:  # noqa: N802
        return self.rect().contains(pos)

    def _track(self) -> QSize:
        height = self.fontMetrics().height()
        return QSize(round(height * 1.9), height)

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        colours, size = self.palette(), self._track()
        track = QRectF(1, (self.height() - size.height()) / 2, size.width(), size.height())
        on = self.isChecked()
        painter.setPen(colours.color(QPalette.ColorRole.Text if self.hasFocus() else QPalette.ColorRole.PlaceholderText))
        painter.setBrush(colours.brush(QPalette.ColorRole.Highlight if on else QPalette.ColorRole.Base))
        painter.drawRoundedRect(track, track.height() / 2, track.height() / 2)
        knob = QRectF(0, 0, track.height() - 6, track.height() - 6)
        knob.moveCenter(track.center())
        knob.moveLeft(track.right() - knob.width() - 3 if on else track.left() + 3)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(colours.brush(QPalette.ColorRole.HighlightedText if on else QPalette.ColorRole.PlaceholderText))
        painter.drawEllipse(knob)
        painter.setPen(colours.color(QPalette.ColorRole.WindowText))
        painter.drawText(self.rect().adjusted(size.width() + 9, 0, 0, 0),
                         Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextShowMnemonic, self.text())


class Section(QTextEdit):
    """The original text or the translation: one paragraph for each line, which can be selected but not edited.

    Text appears word by word. Whole words, because half a Bengali word can look wrong.
    """

    def __init__(self, name: str, hint: str) -> None:
        super().__init__(readOnly=True, placeholderText=hint)
        self.setAccessibleName(name)
        self.setFont(reading_font())
        self.setUndoRedoEnabled(False)
        self.setTabChangesFocus(True)
        self.setMinimumHeight(70)
        self._texts: list[tuple[str, bool]] = []  # the full text of each row, and whether it is quiet
        self._words: deque[tuple[int, str, bool]] = deque()  # still to be typed: row, text, whether it starts the row
        self._typing = QTimer(self, interval=TYPE_EVERY)
        self._typing.timeout.connect(self._type)
        self._follow = True  # keep the newest line in view
        scroll = self.verticalScrollBar()
        scroll.valueChanged.connect(self._scrolled)
        scroll.rangeChanged.connect(self._range_changed)

    def write(self, row: int, text: str, quiet: bool) -> None:
        """Write or replace one line. Rows are added in order."""
        text = " ".join(text.split())  # one paragraph, whatever the text holds
        if row == len(self._texts):
            self._texts.append((text, quiet))
        elif self._texts[row] != (text, quiet):
            self._texts[row] = (text, quiet)
            self._words = deque(word for word in self._words if word[0] != row)
        else:
            return
        if quiet:
            self._put(row, text, True)
            return
        if row >= self.document().blockCount():
            self._put(row, "", True)  # rows are typed in turn, so each needs its place now
        self._words.extend((row, word if i == 0 else f" {word}", i == 0) for i, word in enumerate(text.split()))
        self._typing.start()

    def finish(self) -> None:
        """Show at once everything that is still being typed."""
        self._type(len(self._words))

    def _type(self, count: int = 0) -> None:
        """Show the next word, or several if many are waiting, so that the text never falls far behind."""
        for _ in range(count or min(len(self._words), 1 + len(self._words) // 30)):
            self._put(*self._words.popleft())
        if not self._words:
            self._typing.stop()

    def _put(self, row: int, text: str, whole: bool) -> None:
        """Make `text` the whole of a row, or add it to the end of the row."""
        with self._selection_kept():
            cursor = QTextCursor(self.document())
            cursor.beginEditBlock()
            if row == self.document().blockCount():
                cursor.movePosition(QTextCursor.MoveOperation.End)
                cursor.insertBlock()
            cursor.setPosition(self.document().findBlockByNumber(row).position())
            cursor.movePosition(QTextCursor.MoveOperation.EndOfBlock, QTextCursor.MoveMode.KeepAnchor if whole else
                                QTextCursor.MoveMode.MoveAnchor)
            if whole:
                spacing = QTextBlockFormat()
                spacing.setBottomMargin(6)
                cursor.setBlockFormat(spacing)
            cursor.insertText(text, self._colour(self._texts[row][1]))
            cursor.endEditBlock()

    @contextmanager
    def _selection_kept(self) -> Iterator[None]:
        """Text selected up to the end must not take in what is added there."""
        chosen, place = self.textCursor(), self.verticalScrollBar().value()
        start, end = chosen.anchor(), chosen.position()
        at_end = chosen.hasSelection() and chosen.selectionEnd() == self.document().characterCount() - 1
        yield
        if at_end and max(start, end) < self.document().characterCount():
            chosen.setPosition(start)
            chosen.setPosition(end, QTextCursor.MoveMode.KeepAnchor)
            self.setTextCursor(chosen)
            if not self._follow:
                self.verticalScrollBar().setValue(place)

    def _colour(self, quiet: bool) -> QTextCharFormat:
        colour = QTextCharFormat()
        colour.setForeground(self.palette().brush(
            QPalette.ColorRole.PlaceholderText if quiet else QPalette.ColorRole.Text))
        return colour

    def empty(self) -> None:
        self._typing.stop()
        self._words.clear()
        self._texts.clear()
        self.clear()
        self._follow = True

    def selected_or_all(self) -> str:
        if self.textCursor().hasSelection():
            return self.textCursor().selection().toPlainText()
        self.finish()
        return self.toPlainText()

    def createMimeDataFromSelection(self) -> QMimeData:  # noqa: N802 - Qt's name
        data = QMimeData()  # without the colours, which could be unreadable where it is pasted
        data.setText(self.textCursor().selection().toPlainText())
        return data

    def _scrolled(self, value: int) -> None:
        self._follow = value >= self.verticalScrollBar().maximum() - 4

    def _range_changed(self, _low: int, high: int) -> None:
        if self._follow:
            self.verticalScrollBar().setValue(high)


class SettingsDialog(QDialog):
    """Chooses the exact microphone and speaker."""

    def __init__(self, settings: Settings, devices: list[Device], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.settings = settings
        self.mic = self._choices(devices, False, settings.mic_id, settings.mic_name)
        self.speaker = self._choices(devices, True, settings.speaker_id, settings.speaker_name)
        form = QFormLayout()
        form.addRow("&Microphone (You)", self.mic)
        form.addRow("&Speaker (Others)", self.speaker)
        note = QLabel("Choose the speaker or headphones you hear the meeting through.\n"
                      "Changes are used the next time you press Start.")
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(note)
        layout.addWidget(buttons)

    @staticmethod
    def _choices(devices: list[Device], computer_audio: bool, id: str, name: str) -> QComboBox:
        box = QComboBox()
        box.addItem("System default", ("", ""))
        for device in devices:
            if device.computer_audio == computer_audio:
                box.addItem(device.name.removeprefix("Monitor of "), (device.id, device.name))
        if id and all(box.itemData(i)[0] != id for i in range(box.count())):
            box.addItem(f"{name.removeprefix('Monitor of ') or id} (not connected)", (id, name))
        for i in range(box.count()):
            if box.itemData(i)[0] == id:
                box.setCurrentIndex(i)
        return box

    def accept(self) -> None:
        self.settings.mic_id, self.settings.mic_name = self.mic.currentData()
        self.settings.speaker_id, self.settings.speaker_name = self.speaker.currentData()
        super().accept()


class MainWindow(QWidget):
    _event = Signal(object)  # from the pipeline's threads
    _call = Signal(object)  # a function to run in the window's thread
    closed = Signal(bool)  # everything has ended; False if a thread would not stop

    def __init__(self, settings: Settings | None = None,
                 make_pipeline: Callable[[Callable[[Event], None]], Pipeline] = Pipeline) -> None:
        super().__init__()
        self.settings = settings or Settings.load()
        self.state = IDLE
        self.lines: dict[int, Line] = {}  # what the window shows, by id
        self._rows: dict[int, int] = {}
        self._cleared = 0  # lines up to this id were cleared, so late translations of them are ignored
        self._unsaved = False
        self._waiting = 0
        self._loading = {"speech", "translation"} if self.settings.translate else {"speech"}
        self._problems: dict[str, str] = {}  # shown above the lines, by part
        self._save_then_close = False
        self._ending = False  # closing has begun
        self._ended = False  # every thread has ended

        self._build()
        self._event.connect(self._on_event, Qt.ConnectionType.QueuedConnection)
        self._call.connect(lambda function: function(), Qt.ConnectionType.QueuedConnection)
        self._timer = QTimer(self, interval=100)
        self._timer.timeout.connect(self._tick)
        self._timer.start()
        self._refresh()

        self.pipeline = make_pipeline(self._event.emit)
        self.pipeline.language = self.settings.language
        self.pipeline.translate = self.settings.translate
        self.pipeline.start()  # loads the models in the background

    # ------------------------------------------------------------ the parts of the window

    def _build(self) -> None:
        self.setWindowTitle("Speech translator")
        self.resize(self.settings.width, self.settings.height)

        self.source = self._combo(SOURCES, self.settings.source)
        self.source.currentIndexChanged.connect(self._source_changed)
        self.language = self._combo(LANGUAGES, self.settings.language)
        self.language.currentIndexChanged.connect(self._language_changed)
        self.start_button = QPushButton("&Start")
        self.start_button.setMinimumWidth(110)
        self.start_button.clicked.connect(self._start_or_stop)
        self.translate = Switch("&Translate", toolTip="Show a translation below the original")
        self.translate.setChecked(self.settings.translate)
        self.translate.toggled.connect(self._set_translate)
        self.on_top = QCheckBox("&Keep on top")
        self.on_top.setChecked(self.settings.keep_on_top)
        self.on_top.toggled.connect(self._set_on_top)
        if self.settings.keep_on_top:
            self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint)
        self.settings_button = QPushButton("S&ettings...")
        self.settings_button.clicked.connect(self._open_settings)
        top = QHBoxLayout()
        for text, box in (("S&ource", self.source), ("&Language", self.language)):
            label = QLabel(text)
            label.setBuddy(box)
            top.addWidget(label)
            top.addWidget(box)
            top.addSpacing(12)
        top.addWidget(self.start_button)
        top.addSpacing(12)
        top.addWidget(self.translate)
        top.addStretch()
        top.addWidget(self.on_top)
        top.addWidget(self.settings_button)

        self.meters: dict[str, tuple[QLabel, QProgressBar]] = {}
        levels = QHBoxLayout()
        for label, text in ((YOU, "Mic level"), (OTHERS, "Computer level")):
            bar = QProgressBar(maximum=100, textVisible=False)
            bar.setFixedHeight(10)
            bar.setAccessibleName(text)
            self.meters[label] = (QLabel(text), bar)
            levels.addWidget(self.meters[label][0])
            levels.addWidget(bar, 1)

        self.notice = QFrame(frameShape=QFrame.Shape.StyledPanel)
        self.notice_text = QLabel(wordWrap=True, textFormat=Qt.TextFormat.PlainText)
        self.notice_text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.retry_button = QPushButton("&Retry")
        self.retry_button.clicked.connect(self._retry)
        row = QHBoxLayout(self.notice)
        row.addWidget(self.notice_text, 1)
        row.addWidget(self.retry_button)

        self.original = Section("Original", "What is said appears here.")
        self.translation = Section("Translation", "The translation appears here.")
        self.copy_original = QPushButton("&Copy")
        self.copy_translation = QPushButton("Co&py")
        self.sections = QSplitter(Qt.Orientation.Vertical, childrenCollapsible=False)
        for name, section, button in (("Original", self.original, self.copy_original),
                                      ("Translation", self.translation, self.copy_translation)):
            button.setToolTip("Copy the selected text, or all of this section")
            button.setAccessibleName(f"Copy {name.lower()}")
            button.clicked.connect(lambda _=False, n=name, s=section: self._copy(n, s))
            title = QLabel(name)
            bold = title.font()
            bold.setBold(True)
            title.setFont(bold)
            heading = QHBoxLayout()
            heading.addWidget(title, 1)
            heading.addWidget(button)
            part = QWidget()
            inside = QVBoxLayout(part)
            inside.setContentsMargins(0, 0, 0, 0)
            inside.addLayout(heading)
            inside.addWidget(section, 1)
            self.sections.addWidget(part)
        self.sections.setSizes([1000, 1000])  # equal shares
        self.translation_part = part
        part.setVisible(self.settings.translate)
        self._sized = self.settings.translate

        self.status = QLabel()
        self.clear_button = QPushButton("Cle&ar")
        self.clear_button.clicked.connect(self._clear)
        self.save_button = QPushButton("Sa&ve")
        self.save_button.clicked.connect(self._save)
        bottom = QHBoxLayout()
        bottom.addWidget(self.status, 1)
        for button in (self.clear_button, self.save_button):
            bottom.addWidget(button)
        self._message = ""
        self._message_timer = QTimer(self, interval=4000, singleShot=True)
        self._message_timer.timeout.connect(lambda: self._say(""))

        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addLayout(levels)
        layout.addWidget(self.notice)
        layout.addWidget(self.sections, 1)
        layout.addLayout(bottom)
        QShortcut(QKeySequence.StandardKey.Save, self, self._save)

    @staticmethod
    def _combo(choices: list[tuple[str, str]], chosen: str) -> QComboBox:
        box = QComboBox()
        for text, value in choices:
            box.addItem(text, value)
        box.setCurrentIndex(max(box.findData(chosen), 0))
        return box

    def _refresh(self) -> None:
        """Make the buttons, meters, notice and status match what is happening."""
        idle = self.state == IDLE
        self.start_button.setText({IDLE: "&Start", STARTING: "Starting...", LISTENING: "&Stop",
                                   FINISHING: "Finishing..."}.get(self.state, "Closing..."))
        self.start_button.setEnabled(self.state == LISTENING or idle and "speech" not in self._problems)
        self.source.setEnabled(idle)
        self.settings_button.setEnabled(idle)
        for button in (self.copy_original, self.copy_translation, self.clear_button, self.save_button):
            button.setEnabled(bool(self.lines))
        used = self.source.currentData()
        for label, source in ((YOU, "mic"), (OTHERS, "computer")):
            for part in self.meters[label]:
                part.setVisible(used in ("both", source))
        self.notice_text.setText("\n".join(self._problems.values()))
        self.notice.setVisible(bool(self._problems))
        self.retry_button.setVisible("translation" in self._problems)
        self.status.setText(self._message or self._status())

    def _status(self) -> str:
        if self.state == CLOSING:
            return "Closing..."
        parts = {STARTING: ["Starting."], LISTENING: ["Listening."], FINISHING: ["Finishing."]}.get(self.state, [])
        if self._loading:
            parts.append("Loading the " + " and ".join(sorted(self._loading)) + " models...")
            behind = self._waiting
        else:
            behind = self._waiting - 1  # one of them is being worked on now
        if behind > 0:
            parts.append(f"Catching up: {behind} waiting")
        if not parts:
            return "The speech models could not be loaded." if "speech" in self._problems else "Ready."
        return " ".join(parts)

    def _say(self, message: str) -> None:
        """Show a short message in the status line for a few seconds."""
        self._message = message
        if message:
            self._message_timer.start()
        self._refresh()

    # ------------------------------------------------------------ recording

    def _in_background(self, work: Callable, done: Callable[[object, Exception | None], None]) -> None:
        """Run `work` in a thread, then `done(result, error)` in the window's thread."""
        def run() -> None:
            result = error = None
            try:
                result = work()
            except Exception as exc:  # noqa: BLE001 - passed to `done`
                if not isinstance(exc, AudioProblem):
                    log.exception("a background task failed")
                error = exc
            self._call.emit(lambda: done(result, error))

        threading.Thread(target=run, name="window-task", daemon=True).start()

    def _start_or_stop(self) -> None:
        if self.state == IDLE:
            self._start()
        elif self.state == LISTENING:
            self._stop()

    def _start(self) -> None:
        self.state = STARTING
        self._problems.pop("audio", None)
        self._problems.pop("note", None)
        self._refresh()
        source, s = self.source.currentData(), self.settings

        def listen() -> None:  # asking the sound system and preparing the recorders can take a moment
            devices = {}
            if source in ("mic", "both"):
                devices[YOU] = saved_device(False, s.mic_id, s.mic_name)
            if source in ("computer", "both"):
                devices[OTHERS] = saved_device(True, s.speaker_id, s.speaker_name)
            self.pipeline.listen(devices)

        self._in_background(listen, self._started)

    def _started(self, _result: object, error: Exception | None) -> None:
        if error:
            self.state = IDLE
            self._problems["audio"] = str(error) if isinstance(error, AudioProblem) else (
                "Recording could not be started. Check the sound settings, then try again.")
        else:
            self.state = LISTENING
            if "speech" in self._problems or self._save_then_close:  # changed while recording was starting
                self._stop()
        self._refresh()
        if self.state == IDLE:
            self._finish_closing()

    def _stop(self) -> None:
        self.state = FINISHING
        self.pipeline.stop()  # returns at once; Finished comes when the queue is empty
        for _, bar in self.meters.values():
            bar.setValue(0)
        self._refresh()

    def _tick(self) -> None:
        """Update the meters, and look for problems with the devices."""
        if self.state != LISTENING:
            return
        problems = []
        for recorder in self.pipeline.recorders:
            bar = self.meters[recorder.label][1]
            # Fall slowly, so that short sounds can be seen.
            bar.setValue(max(level_percent(recorder.take_level()), bar.value() - 8))
            if recorder.problem:
                problems.append(f"{recorder.label}: {recorder.problem}")
        text = "\n".join(problems)
        if text != self._problems.get("audio", ""):
            if text:
                self._problems["audio"] = text
            else:
                self._problems.pop("audio", None)
            self._refresh()

    def _source_changed(self) -> None:
        self.settings.source = self.source.currentData()
        self.settings.save()
        self._refresh()

    def _language_changed(self) -> None:
        self.settings.language = self.pipeline.language = self.language.currentData()
        self.settings.save()

    def _set_translate(self, on: bool) -> None:
        """Show or hide the translation. While it is off, nothing is translated."""
        self.settings.translate = on
        self.settings.save()
        self.translation_part.setVisible(on)
        if on and not self._sized:  # later, the user's own sizes are kept
            self._sized = True
            self.sections.setSizes([1000, 1000])
        self._problems.pop("translation", None)
        (self._loading.add if on else self._loading.discard)("translation")
        self.pipeline.set_translate(on)
        self._refresh()

    def _open_settings(self) -> None:
        self.settings_button.setEnabled(False)

        def show(devices: object, error: Exception | None) -> None:
            self._refresh()
            if self.state != IDLE:
                return
            if error:
                QMessageBox.warning(self, "Settings", str(error) if isinstance(error, AudioProblem) else
                                    "The sound devices could not be listed.")
            elif SettingsDialog(self.settings, devices, self).exec():
                self.settings.save()
                self._problems.pop("audio", None)
                self._refresh()

        self._in_background(list_devices, show)

    def _set_on_top(self, on: bool) -> None:
        self.settings.keep_on_top = on
        self.settings.save()
        if self.windowHandle():
            self.windowHandle().setFlag(Qt.WindowType.WindowStaysOnTopHint, on)  # does not hide the window

    # ------------------------------------------------------------ events from the pipeline

    def _on_event(self, event: Event) -> None:
        if isinstance(event, Line):
            self._show(event)
        elif isinstance(event, Waiting):
            self._waiting = event.count
        elif isinstance(event, Ready):
            self._loading.discard(event.part)
            self._problems.pop(event.part, None)
            if event.note:
                self._problems["note"] = event.note
        elif isinstance(event, Failed) and event.part == "translation" and not self.settings.translate:
            pass  # switched off while its models were loading
        elif isinstance(event, Failed):
            self._loading.discard(event.part)
            self._problems[event.part] = event.problem + (
                "\nSpeech will still be written down, without translations." if event.part == "translation" else
                "\nAfterwards, close this window and start the app again.")
            if event.part == "speech" and self.state == LISTENING:
                self._stop()
        elif isinstance(event, Finished) and self.state == FINISHING:
            self.state = IDLE
            self._refresh()
            self._finish_closing()
        self._refresh()

    def _show(self, line: Line) -> None:
        if line.id <= self._cleared:
            return
        row = self._rows.get(line.id)
        if row is None:
            row = self._rows[line.id] = len(self._rows)
        self.lines[line.id] = line
        self._unsaved = True
        self.original.write(row, original(line), not line.text)
        self.translation.write(row, translation(line) or NOTHING, not line.translation)

    def _retry(self) -> None:
        self._problems.pop("translation", None)
        self._loading.add("translation")
        self.pipeline.retry_translation()
        self._refresh()

    # ------------------------------------------------------------ copy, clear and save

    def _copy(self, name: str, section: Section) -> None:
        selected = section.textCursor().hasSelection()
        QGuiApplication.clipboard().setText(section.selected_or_all())
        self._say(f"Copied the selected {name.lower()} text." if selected else f"Copied the {name.lower()} text.")

    def _clear(self) -> None:
        if self._unsaved and QMessageBox.question(
                self, "Clear", "Clear all the lines? They have not been saved.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel) != QMessageBox.StandardButton.Yes:
            return
        self._cleared = max(self.lines, default=self._cleared)
        self.pipeline.forget_up_to = self._cleared
        self.lines.clear()
        self._rows.clear()
        self.original.empty()
        self.translation.empty()
        self._unsaved = False
        self._refresh()

    def _save(self) -> bool:
        """Ask where, and save as a text file. Returns whether it was saved."""
        if not self.lines:
            return False
        folder = self.settings.save_folder
        if not folder or not Path(folder).is_dir():
            folder = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation)
        name = f"Speech {dt.datetime.now():%Y-%m-%d %H-%M}.txt"
        path, _ = QFileDialog.getSaveFileName(self, "Save as text", str(Path(folder) / name), "Text files (*.txt)")
        if not path:
            return False
        try:
            Path(path).write_text(as_text(list(self.lines.values()), self.settings.translate), encoding="utf-8")
        except OSError:
            log.exception("could not save")
            QMessageBox.warning(self, "Save", "The file could not be saved there. Check that the folder still exists, "
                                              "that you may write to it, and that the disk is not full.")
            return False
        self._unsaved = False
        self.settings.save_folder = str(Path(path).parent)
        self.settings.save()
        self._say(f"Saved {Path(path).name}")
        return True

    # ------------------------------------------------------------ closing

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt's name
        if self._ended:
            event.accept()
            return
        event.ignore()  # the threads must end first, without freezing the window
        if self._ending or self._save_then_close:
            return
        if self._unsaved or self.state in (LISTENING, FINISHING):
            answer = QMessageBox.question(
                self, "Close", "Save the text before closing?" if self.lines else "Stop and close?",
                (QMessageBox.StandardButton.Save if self.lines else QMessageBox.StandardButton.Close)
                | (QMessageBox.StandardButton.Discard if self.lines else QMessageBox.StandardButton.NoButton)
                | QMessageBox.StandardButton.Cancel)
            if answer == QMessageBox.StandardButton.Save:
                if self.state == IDLE:
                    if not self._save():
                        return
                else:  # finish the speech that is waiting, then save everything
                    self._save_then_close = True
                    if self.state == LISTENING:
                        self._stop()
                    return
            elif answer not in (QMessageBox.StandardButton.Discard, QMessageBox.StandardButton.Close):
                return
        self._end()

    def _finish_closing(self) -> None:
        """Save and close, if the user asked for that while speech was still being worked on."""
        if self._save_then_close:
            self._save_then_close = False
            if not self.lines or self._save():
                self._end()

    def _end(self) -> None:
        """End every thread in the background, then close."""
        self._ending = True
        if self.state == STARTING:  # wait for the recorders, or they would start after being stopped
            QTimer.singleShot(100, self._end)
            return
        self.state = CLOSING
        self.settings.width, self.settings.height = self.width(), self.height()
        self.settings.save()
        self._refresh()
        self.hide()

        def ended(result: object, _error: Exception | None) -> None:
            self._ended = True
            self.close()
            self.closed.emit(bool(result))

        self._in_background(lambda: self.pipeline.close(CLOSE_WITHIN, finish=False), ended)
