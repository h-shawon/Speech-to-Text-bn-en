"""The window, with made-up models, devices and recorders. No real window opens and nothing is recorded."""

import datetime as dt
import threading
import time

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from speech_translator import pipeline as pipeline_module
from speech_translator import window as window_module
from speech_translator.audio import OTHERS, YOU, AudioProblem, Device
from speech_translator.config import Settings
from speech_translator.models import ModelProblem
from speech_translator.pipeline import Failed, Line, Pipeline, Waiting
from speech_translator.segmenter import Segment
from speech_translator.transcriber import Transcript
from speech_translator.window import FINISHING, IDLE, LISTENING, MainWindow, SettingsDialog, level_percent

DEVICES = [Device("m1", "Webcam"), Device("m2", "Headset"), Device("s1.monitor", "Monitor of Speakers", True)]
AT = dt.datetime(2026, 12, 22, 10, 42, 5)


class FakeSpeech:
    note = None

    def __init__(self):
        self.go = threading.Event()
        self.go.set()

    def transcribe(self, audio, language):
        self.go.wait(10)
        return Transcript(language, f"text {int(audio[0])}")


class FakeTranslator:
    def translate(self, text, source):
        return f"{source}:{text}"


class FakeRecorder:
    def __init__(self, label, device, on_segment):
        self.label, self.device, self.on_segment, self.problem = label, device, on_segment, None

    def start(self):
        pass

    def stop(self):
        pass

    def take_level(self):
        return 0.5

    def say(self, number):
        self.on_segment(Segment(self.label, np.full(80000, number, np.float32), 0.0, 5.0, spoken_at=AT))


@pytest.fixture(scope="session")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def make(app, monkeypatch):
    windows = []
    monkeypatch.setattr(pipeline_module, "Recorder", FakeRecorder)
    monkeypatch.setattr(window_module, "saved_device",
                        lambda computer, id, name: DEVICES[2] if computer else DEVICES[0])
    monkeypatch.setattr(window_module, "list_devices", lambda: DEVICES)

    def build(speech=None, translation=FakeTranslator, **settings):
        speech = speech or FakeSpeech()
        w = MainWindow(Settings(**{"language": "en", **settings}), lambda on_event: Pipeline(
            on_event, load_speech=speech if callable(speech) else lambda: speech, load_translation=translation))
        w.speech = speech
        windows.append(w)
        w.show()
        return w

    yield build
    for w in windows:
        if isinstance(w.speech, FakeSpeech):
            w.speech.go.set()
        w._unsaved = False
        if not w._ended:
            w._end()
            until(lambda: w._ended)
        assert not any(t.is_alive() for t in w.pipeline._threads)


def until(condition, seconds=5):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "waited too long"
        QTest.qWait(5)


def click(button):
    assert button.isEnabled()
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)


def listening(w):
    until(lambda: not w._loading)
    click(w.start_button)
    until(lambda: w.state == LISTENING)
    return {r.label: r for r in w.pipeline.recorders}


def cells(w, row):
    return [w.table.item(row, column).text() for column in range(3)]


def add(w, count, first=1, **options):
    for i in range(first, first + count):
        w._on_event(Line(i, YOU, AT, 1.0, "en", f"text {i}", **{"translation": f"other {i}", **options}))


def answer(monkeypatch, button):
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a: asked.append(a) or button)
    return asked


def test_a_whole_session(make):
    w = make()
    recorders = listening(w)
    assert w.start_button.text() == "&Stop" and not w.source.isEnabled()
    recorders[OTHERS].say(1)
    recorders[YOU].say(2)
    until(lambda: w.table.rowCount() == 2 and cells(w, 1)[2] == "en:text 2")
    assert cells(w, 0) == ["10:42  Others", "text 1", "en:text 1"]
    assert cells(w, 1) == ["10:42  You", "text 2", "en:text 2"]
    click(w.start_button)
    until(lambda: w.state == IDLE)
    assert w.start_button.text() == "&Start" and w.status.text() == "Ready."
    listening(w)  # and again


def test_the_window_answers_while_the_models_work_and_stop_finishes_the_queue(make):
    w = make()
    w.speech.go.clear()
    recorders = listening(w)
    for i in range(3):
        recorders[YOU].say(i)
    until(lambda: "Catching up: 2 waiting" in w.status.text())
    started = time.monotonic()
    click(w.start_button)
    assert time.monotonic() - started < 0.5 and w.state == FINISHING
    assert "Finishing" in w.status.text() and not w.start_button.isEnabled()
    w.speech.go.set()
    until(lambda: w.state == IDLE)
    assert [cells(w, r)[2] for r in range(3)] == ["en:text 0", "en:text 1", "en:text 2"]


def test_the_original_is_shown_before_its_translation(make):
    w = make()
    add(w, 1, translation=None)
    assert cells(w, 0) == ["10:42  You", "text 1", "Translating..."]
    add(w, 1)
    assert w.table.rowCount() == 1 and cells(w, 0)[2] == "other 1"


def test_loading_is_shown_and_start_works_meanwhile(make):
    ready = threading.Event()

    def slow():
        ready.wait(10)
        return FakeSpeech()

    w = make(speech=slow)
    until(lambda: w._loading == {"speech"})
    assert w.status.text() == "Loading the speech models..."
    click(w.start_button)
    until(lambda: w.state == LISTENING)
    w.pipeline.recorders[0].say(1)
    until(lambda: "Catching up: 1 waiting" in w.status.text())
    ready.set()
    until(lambda: w.table.rowCount() == 1)


def test_a_missing_translation_model_can_be_retried(make):
    found = threading.Event()

    def load():
        if not found.is_set():
            raise ModelProblem("Translation model missing")
        return FakeTranslator()

    w = make(translation=load)
    recorders = listening(w)
    assert w.notice.isVisible() and "Translation model missing" in w.notice_text.text()
    recorders[YOU].say(1)
    until(lambda: w.table.rowCount() == 1 and "Not translated" in cells(w, 0)[2])
    assert cells(w, 0)[1] == "text 1"
    found.set()
    click(w.retry_button)
    until(lambda: cells(w, 0)[2] == "en:text 1")
    assert not w.notice.isVisible()


def test_a_missing_speech_model_is_explained(make):
    def load():
        raise ModelProblem("Speech model missing")

    w = make(speech=load)
    until(lambda: not w._loading)
    assert "Speech model missing" in w.notice_text.text()
    assert not w.start_button.isEnabled() and w.retry_button.isHidden()


def test_a_missing_device_is_explained(make, monkeypatch):
    def missing(*args):
        raise AudioProblem("No microphone was found.")

    w = make()
    monkeypatch.setattr(window_module, "saved_device", missing)
    until(lambda: not w._loading)
    click(w.start_button)
    until(lambda: w.state == IDLE)
    assert w.notice_text.text() == "No microphone was found." and w.start_button.isEnabled()


def test_a_surprise_while_starting_is_not_shown_raw(make, monkeypatch):
    def broken(*args):
        raise RuntimeError("0xDEAD")

    w = make()
    monkeypatch.setattr(window_module, "saved_device", broken)
    click(w.start_button)
    until(lambda: w.state == IDLE)
    assert "could not be started" in w.notice_text.text() and "0xDEAD" not in w.notice_text.text()


def test_an_unplugged_device_is_explained_while_the_other_goes_on(make):
    w = make()
    recorders = listening(w)
    recorders[YOU].problem = "Webcam was disconnected."
    until(lambda: w.notice.isVisible())
    assert w.notice_text.text() == "You: Webcam was disconnected."
    assert w.state == LISTENING and w.meters[OTHERS][1].value() > 0


def test_source_chooses_what_is_recorded_and_is_remembered(make):
    w = make()
    w.source.setCurrentIndex(w.source.findData("computer"))
    assert w.meters[YOU][1].isHidden() and not w.meters[OTHERS][1].isHidden()
    assert list(listening(w)) == [OTHERS]
    assert Settings.load().source == "computer"


def test_language_can_change_while_listening(make):
    w = make()
    recorders = listening(w)
    w.language.setCurrentIndex(w.language.findData("bn"))
    recorders[YOU].say(1)
    until(lambda: w.table.rowCount() == 1 and cells(w, 0)[2].startswith("bn:"))
    assert Settings.load().language == "bn"


def test_new_lines_are_followed_until_the_user_scrolls_up(make):
    w = make()
    bar = w.table.verticalScrollBar()
    add(w, 60)
    QTest.qWait(100)
    assert bar.maximum() > 0 and bar.value() == bar.maximum()
    bar.setValue(bar.maximum() // 2)
    place = bar.value()
    add(w, 5, first=61)
    QTest.qWait(100)
    assert bar.value() == place
    bar.setValue(bar.maximum())  # back at the end: follow again
    add(w, 5, first=66)
    QTest.qWait(100)
    assert bar.value() == bar.maximum()


def test_long_text_is_shown_in_full(make):
    w = make()
    add(w, 1)
    short = w.table.rowHeight(0)
    w._on_event(Line(2, YOU, AT, 1.0, "bn", "আমাদের গ্রামের নাম শিমুলপুর। " * 12, "Our village. " * 12))
    tall = w.table.rowHeight(1)
    assert tall > 3 * short
    w.resize(w.width() * 2, w.height())
    QTest.qWait(200)
    assert w.table.rowHeight(1) < tall


def test_the_saved_file_and_the_copy_match_the_window(make, monkeypatch, tmp_path):
    w = make()
    add(w, 2)
    w._on_event(Line(3, OTHERS, AT, 1.0, "bn", "ধন্যবাদ।", "Thank you."))
    w._on_event(Line(4, OTHERS, AT, 1.0, "en"))
    file = tmp_path / "meeting.txt"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(file), ""))
    click(w.save_button)
    saved = file.read_text(encoding="utf-8")
    shown = ["\n".join(c for c in cells(w, r) if c) for r in range(w.table.rowCount())]
    assert saved == "\n\n".join(shown) + "\n"
    assert "10:42  Others\nধন্যবাদ।\nThank you." in saved and "(no words recognised)" in saved
    assert Settings.load().save_folder == str(tmp_path)
    click(w.copy_button)
    assert QApplication.clipboard().text() == saved
    w.table.selectRow(2)
    click(w.copy_button)
    assert QApplication.clipboard().text() == "10:42  Others\nধন্যবাদ।\nThank you.\n"


def test_a_save_that_fails_is_explained(make, monkeypatch):
    shown = []
    w = make()
    add(w, 1)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: ("/nowhere/at/all.txt", ""))
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: shown.append(a[2]))
    assert not w._save()
    assert "could not be saved" in shown[0] and "Errno" not in shown[0] and w._unsaved


def test_clear_asks_first_and_ignores_late_translations(make, monkeypatch):
    w = make()
    add(w, 1, translation=None)
    answer(monkeypatch, QMessageBox.StandardButton.Cancel)
    click(w.clear_button)
    assert w.table.rowCount() == 1
    answer(monkeypatch, QMessageBox.StandardButton.Yes)
    click(w.clear_button)
    add(w, 1)  # its translation arrives late
    assert w.table.rowCount() == 0 and not w.save_button.isEnabled()
    add(w, 1, first=2)
    assert w.table.rowCount() == 1


def threads_end(w):
    until(lambda: w._ended)
    return w.isHidden() and not any(t.is_alive() for t in w.pipeline._threads)


def test_closing_with_nothing_to_lose_just_closes(make, monkeypatch):
    asked = answer(monkeypatch, QMessageBox.StandardButton.Cancel)
    w = make()
    until(lambda: not w._loading)
    w.close()
    w.close()  # impatient
    assert threads_end(w) and not asked


def test_closing_while_listening_can_be_cancelled(make, monkeypatch):
    w = make()
    listening(w)
    answer(monkeypatch, QMessageBox.StandardButton.Cancel)
    w.close()
    assert w.isVisible() and w.state == LISTENING


def test_closing_without_saving_does_not_wait_for_the_queue(make, monkeypatch):
    w = make()
    w.speech.go.clear()
    recorders = listening(w)
    add(w, 1)
    for i in range(20):
        recorders[YOU].say(i)
    answer(monkeypatch, QMessageBox.StandardButton.Discard)
    w.close()
    w.speech.go.set()
    assert threads_end(w)
    assert len(w.lines) < 5


def test_save_then_close_includes_the_speech_that_was_waiting(make, monkeypatch, tmp_path):
    w = make()
    recorders = listening(w)
    recorders[YOU].say(1)
    until(lambda: w.table.rowCount() == 1)
    w.speech.go.clear()
    recorders[YOU].say(2)
    file = tmp_path / "all.txt"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(file), ""))
    answer(monkeypatch, QMessageBox.StandardButton.Save)
    w.close()
    assert w.isVisible() and w.state == FINISHING
    w.speech.go.set()
    assert threads_end(w)
    assert "en:text 1" in file.read_text() and "en:text 2" in file.read_text()


def test_closing_while_recording_is_starting(make, monkeypatch):
    hold = threading.Event()
    w = make()
    monkeypatch.setattr(window_module, "saved_device", lambda *a: hold.wait(5) and DEVICES[0])
    click(w.start_button)
    w.close()
    QTest.qWait(150)
    hold.set()
    assert threads_end(w)


def test_settings_dialog_keeps_the_choice_and_shows_a_missing_device(app):
    settings = Settings(mic_id="gone", mic_name="Old mic")
    dialog = SettingsDialog(settings, DEVICES)
    assert dialog.mic.currentText() == "Old mic (not connected)"
    assert [dialog.speaker.itemText(i) for i in range(dialog.speaker.count())] == ["System default", "Speakers"]
    dialog.mic.setCurrentText("Headset")
    dialog.speaker.setCurrentIndex(1)
    dialog.accept()
    assert (settings.mic_id, settings.speaker_id) == ("m2", "s1.monitor")


def test_levels():
    assert [level_percent(x) for x in (0, 0.001, 0.0316, 1, 2)] == [0, 0, 50, 100, 100]


def test_status_counts_only_what_is_really_waiting(make):
    w = make()
    until(lambda: not w._loading)
    w._on_event(Waiting(1))
    assert w.status.text() == "Ready."
    w._on_event(Failed("speech", "Broken."))
    assert "could not be loaded" in w.status.text()
