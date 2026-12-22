"""Segment rules, checked with a made-up detector: any sound counts as speech."""

import numpy as np
import pytest

from speech_translator.segmenter import SAMPLE_RATE, WINDOW, Segmenter, SpeechDetector

STEP = WINDOW / SAMPLE_RATE  # times are only as exact as one window


def loud(window):
    return 1.0 if np.abs(window).max() > 0.1 else 0.0


def sound(seconds, level=0.5):
    return np.full(int(seconds * SAMPLE_RATE), level, dtype=np.float32)


def silence(seconds):
    return sound(seconds, 0.0)


def run(*parts, detector=loud, block=1536):
    s = Segmenter("You", detector)
    audio = np.concatenate(parts)
    out = []
    for i in range(0, len(audio), block):
        out += s.feed(audio[i : i + block])
    return out + s.flush(), s, audio


def test_silence_gives_nothing():
    segments, s, _ = run(silence(30))
    assert segments == [] and s.ignored == 0


def test_a_long_pause_splits_and_times_are_right():
    segments, _, audio = run(silence(1), sound(2), silence(1), sound(1), silence(1))
    assert [(x.start, x.end) for x in segments] == [
        (pytest.approx(0.8, abs=2 * STEP), pytest.approx(3.2, abs=2 * STEP)),
        (pytest.approx(3.8, abs=2 * STEP), pytest.approx(5.2, abs=2 * STEP)),
    ]
    for x in segments:
        at = round(x.start * SAMPLE_RATE)
        assert np.array_equal(x.audio, audio[at : at + len(x.audio)])
        assert x.label == "You" and x.at_pause and x.audio.dtype == np.float32


def test_a_short_pause_does_not_split():
    assert len(run(sound(1), silence(0.4), sound(1), silence(1))[0]) == 1


def test_short_pauses_inside_a_segment_are_reported():
    (segment,), _, _ = run(silence(1), sound(1), silence(0.4), sound(1), silence(0.05), sound(1), silence(1))
    assert len(segment.pauses) == 1  # not the tiny one, nor the silence before and after
    start, end = segment.pauses[0]
    assert segment.start + start == pytest.approx(2.0, abs=2 * STEP)
    assert end - start == pytest.approx(0.4, abs=2 * STEP)


def test_segments_never_overlap():
    first, second = run(sound(1), silence(0.65), sound(1), silence(1))[0]
    assert second.start >= first.end


def test_very_short_sounds_are_dropped_and_counted():
    segments, s, _ = run(silence(1), sound(0.15), silence(1), sound(0.5), silence(1))
    assert len(segments) == 1 and s.ignored == 1


def test_long_speech_is_cut_without_losing_or_repeating_anything():
    speech = np.random.default_rng(0).uniform(0.2, 0.9, 40 * SAMPLE_RATE).astype(np.float32)
    segments, _, _ = run(speech)
    assert all(x.seconds <= 12 for x in segments)
    assert [x.at_pause for x in segments] == [False] * (len(segments) - 1) + [True]
    joined = np.concatenate([x.audio for x in segments])
    assert np.array_equal(joined[: len(speech)], speech) and not joined[len(speech) :].any()


def test_long_speech_is_cut_at_the_quietest_place():
    segments, _, _ = run(sound(9), sound(0.2, 0.15), sound(5), silence(1))
    assert segments[0].end == pytest.approx(9.1, abs=0.1)


def test_long_speech_prefers_a_short_pause():
    segments, _, _ = run(sound(10), silence(0.3), sound(5), silence(1))
    assert segments[0].end == pytest.approx(10.15, abs=0.15)


def test_the_short_end_of_long_speech_is_kept():
    segments, s, audio = run(sound(12.05), silence(1))
    assert len(segments) == 2 and s.ignored == 0
    assert segments[1].start == segments[0].end and segments[1].end >= 12.05


def test_stopping_keeps_speech_in_progress():
    segments, _, _ = run(silence(1), sound(1.01))
    assert len(segments) == 1 and segments[0].end >= 2.01


def test_block_size_does_not_matter():
    parts = [silence(1), sound(14), silence(1), sound(1), silence(1)]
    times = [[(x.start, x.end) for x in run(*parts, block=b)[0]] for b in (100, 512, 1536, 50000)]
    assert all(t == times[0] for t in times)


def test_live_detector_matches_the_librarys_own():
    from faster_whisper.vad import get_vad_model

    # Under a second, because ours starts afresh after a second of quiet and the library's does not.
    audio = np.random.default_rng(1).normal(0, 0.1, 30 * WINDOW).astype(np.float32)
    live = SpeechDetector()
    ours = [live(audio[i : i + WINDOW]) for i in range(0, len(audio), WINDOW)]
    theirs = get_vad_model()(audio.copy())
    assert np.allclose(ours[:-1], theirs[:-1], atol=1e-4)


def test_detector_starts_afresh_after_quiet():
    noise = np.random.default_rng(3).normal(0, 0.05, 5 * WINDOW).astype(np.float32)

    def scores(detector):
        return [detector(noise[i : i + WINDOW]) for i in range(0, len(noise), WINDOW)]

    used = SpeechDetector()
    for _ in range(32 * 20):  # a whole number of 1-second quiet periods
        used(np.zeros(WINDOW, dtype=np.float32))
    assert scores(used) == scores(SpeechDetector())


def test_real_detector_ignores_silence_and_noise():
    noise = np.random.default_rng(2).normal(0, 0.003, 20 * SAMPLE_RATE).astype(np.float32)
    s = Segmenter("You")
    assert s.feed(silence(20)) + s.feed(noise) + s.flush() == []
