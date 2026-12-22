"""The window. Audio, speech and translation run in worker threads and reach it only through Qt signals."""

from __future__ import annotations

import datetime as dt
import logging
import math
import threading
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QStandardPaths, Qt, QTimer, Signal
from PySide6.QtGui import QFont, QGuiApplication, QKeySequence, QPalette, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QFrame,
    QHBoxLayout, QHeaderView, QLabel, QMessageBox, QProgressBar, QPushButton, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

from .audio import OTHERS, YOU, AudioProblem, Device, list_devices, saved_device
from .config import Settings
from .pipeline import Event, Failed, Finished, Line, Pipeline, Ready, Waiting

log = logging.getLogger(__name__)

SOURCES = [("Both", "both"), ("Microphone", "mic"), ("Computer audio", "computer")]
LANGUAGES = [("Detect", "detect"), ("Bengali", "bn"), ("English", "en")]
WHO, ORIGINAL, TRANSLATION = range(3)
NO_WORDS = "(no words recognised)"
TRANSLATING = "Translating..."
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


def as_text(lines: list[Line]) -> str:
    """Lines as they are copied and saved: the same words as in the window."""
    blocks = ["\n".join(part for part in (who(line), original(line), translation(line)) if part) for line in lines]
    return "\n\n".join(blocks) + "\n"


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
        self._loading = {"speech", "translation"}
        self._problems: dict[str, str] = {}  # shown above the lines, by part
        self._follow = True  # keep the newest line in view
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

        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Time", "Original", "Translation"])
        self.table.setFont(reading_font())
        self.table.verticalHeader().hide()
        self.table.setWordWrap(True)
        self.table.setTextElideMode(Qt.TextElideMode.ElideNone)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.table.setTabKeyNavigation(False)
        header = self.table.horizontalHeader()
        header.setSectionsClickable(False)
        header.setHighlightSections(False)
        header.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        header.setSectionResizeMode(WHO, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(ORIGINAL, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(TRANSLATION, QHeaderView.ResizeMode.Stretch)
        header.resizeSection(WHO, self.table.fontMetrics().horizontalAdvance("00:00  Others") + 24)
        # When the width changes, so do the row heights. Wait until the resizing pauses, because it is slow.
        self._fit_rows = QTimer(self, interval=60, singleShot=True)
        self._fit_rows.timeout.connect(self.table.resizeRowsToContents)
        header.sectionResized.connect(lambda *_: self._fit_rows.start())
        scroll = self.table.verticalScrollBar()
        scroll.valueChanged.connect(self._scrolled)
        scroll.rangeChanged.connect(self._range_changed)

        self.status = QLabel()
        self.copy_button = QPushButton("&Copy", toolTip="Copy the selected lines, or all of them")
        self.copy_button.clicked.connect(self._copy)
        self.clear_button = QPushButton("Cle&ar")
        self.clear_button.clicked.connect(self._clear)
        self.save_button = QPushButton("Sa&ve")
        self.save_button.clicked.connect(self._save)
        bottom = QHBoxLayout()
        bottom.addWidget(self.status, 1)
        for button in (self.copy_button, self.clear_button, self.save_button):
            bottom.addWidget(button)
        self._message = ""
        self._message_timer = QTimer(self, interval=4000, singleShot=True)
        self._message_timer.timeout.connect(lambda: self._say(""))

        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addLayout(levels)
        layout.addWidget(self.notice)
        layout.addWidget(self.table, 1)
        layout.addLayout(bottom)
        QShortcut(QKeySequence.StandardKey.Copy, self, self._copy)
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
        for button in (self.copy_button, self.clear_button, self.save_button):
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
            row = self._rows[line.id] = self.table.rowCount()
            self.table.insertRow(row)
            for column in range(3):
                item = QTableWidgetItem()
                item.setTextAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
                self.table.setItem(row, column, item)
        self.lines[line.id] = line
        self._unsaved = True
        for column, text, quiet in ((WHO, who(line), True), (ORIGINAL, original(line), not line.text),
                                    (TRANSLATION, translation(line), not line.translation)):
            item = self.table.item(row, column)
            item.setText(text)
            role = QPalette.ColorRole.PlaceholderText if quiet else QPalette.ColorRole.Text
            item.setForeground(self.table.palette().brush(role))
        self.table.resizeRowToContents(row)

    def _retry(self) -> None:
        self._problems.pop("translation", None)
        self._loading.add("translation")
        self.pipeline.retry_translation()
        self._refresh()

    # ------------------------------------------------------------ following new lines

    def _scrolled(self, value: int) -> None:
        self._follow = value >= self.table.verticalScrollBar().maximum() - 4

    def _range_changed(self, _low: int, high: int) -> None:
        if self._follow:
            self.table.verticalScrollBar().setValue(high)

    # ------------------------------------------------------------ copy, clear and save

    def _copy(self) -> None:
        if not self.lines:
            return
        rows = {index.row() for index in self.table.selectionModel().selectedRows()}
        chosen = [line for line in self.lines.values() if not rows or self._rows[line.id] in rows]
        QGuiApplication.clipboard().setText(as_text(chosen))
        self._say("Copied 1 line." if len(chosen) == 1 else f"Copied {len(chosen)} lines.")

    def _clear(self) -> None:
        if self._unsaved and QMessageBox.question(
                self, "Clear", "Clear all the lines? They have not been saved.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel) != QMessageBox.StandardButton.Yes:
            return
        self._cleared = max(self.lines, default=self._cleared)
        self.lines.clear()
        self._rows.clear()
        self.table.setRowCount(0)
        self._unsaved, self._follow = False, True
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
            Path(path).write_text(as_text(list(self.lines.values())), encoding="utf-8")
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
