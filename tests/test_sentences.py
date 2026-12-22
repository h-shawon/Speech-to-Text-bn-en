"""Bengali sentence breaks. The sentences are made up, with the shapes that lost content in Phase 1."""

import pytest

from speech_translator.sentences import add_breaks, match_pauses, split_sentences
from speech_translator.transcriber import Word

# (sentences, a word in each sentence's English)
SHORT_FACTS = [  # like clip 2: short facts with no verb, then thanks
    ("আমাদের গ্রামের নাম শিমুলপুর", ("village",)),
    ("শিমুলপুরের পাশের নদীর নাম তিতাস", ("river",)),
    ("তিতাস একটি খুবই সুন্দর নদী এখানে অনেক মানুষ মাছ ধরে", ("fish",)),
    ("ধন্যবাদ", ("thank",)),
]
LONG_RUN = [  # like clip 3: a long run, and an ending that starts with "now"
    ("এটা আমাদের দ্বিতীয় মিটিং", ("meeting",)),
    ("মিটিংটা খুব ভালোভাবেই চলছে", ("going", "well")),
    ("আমি দেখতে পাচ্ছি যে সবাই ঠিক সময়ে এসেছে এবং সবাই মন দিয়ে কথা শুনছে", ("everyone", "everybody", "all")),
    ("এখন দেখার বিষয় যে বাকি কাজগুলো সময়মতো শেষ হয় কিনা", ("time",)),
]
THANKS_TWICE = [  # like clip 5: thanks in the middle and at the end
    ("আশা করি আপনারা সবাই ভালো আছেন এবং সবার কাজ ঠিকভাবেই চলছে", ("hope",)),
    ("ধন্যবাদ", ("thank",)),
    ("আমার কথা এখানেই শেষ", ("end", "finish", "over", "done", "all")),
    ("আমি গতকাল তিনবার আপনাকে ফোন করেছি", ("call", "phone")),
    ("থ্যাংক ইউ", ("thank",)),
]
CLIPS = {"short facts": SHORT_FACTS, "long run": LONG_RUN, "thanks twice": THANKS_TWICE}


def joined(clip):
    return " ".join(sentence for sentence, _ in clip)


def gaps_for(text, **after):
    """Pauses after the given words, for example gaps_for("ক খ গ", খ=0.4)."""
    return [after.get(w, 0.0) for w in text.split()[:-1]]


def pieces(text, gaps=None, **options):
    result = add_breaks(text, gaps, **options)
    assert result.replace("।", "") == text.replace("।", "")  # the words are never changed
    return [s.rstrip("।") for s in split_sentences(result)]


@pytest.mark.parametrize("clip", CLIPS.values(), ids=CLIPS)
def test_breaks_from_the_text_alone_when_times_are_missing(clip):
    expected = [sentence for sentence, _ in clip]
    got = pieces(joined(clip))
    # A long sentence may be broken again at "and", but every true sentence end must be found.
    text = " | ".join(got)
    for sentence in expected[1:]:
        assert f"| {sentence.split()[0]} " in text + " ", got
    assert got[-1] == expected[-1] or expected[-1].endswith(got[-1])


def test_a_pause_and_a_verb_together_make_a_break():
    text = "কাজটা ভালোভাবে চলছে রহিম সাহেব অফিসে বসে আছেন"
    assert pieces(text) == [text]
    assert pieces(text, gaps_for(text, চলছে=0.35)) == ["কাজটা ভালোভাবে চলছে", "রহিম সাহেব অফিসে বসে আছেন"]


def test_a_hesitation_in_mid_sentence_adds_no_break():
    text = "আমি আগামী সপ্তাহে ঢাকা শহরে যাব"
    for word in text.split()[:-1]:
        assert pieces(text, gaps_for(text, **{word: 0.4})) == [text]


def test_a_long_pause_breaks_unless_the_words_belong_together():
    text = "আমাদের প্রথম কাজের বিষয় বাজেট দ্বিতীয় বিষয় নতুন অফিসের ঠিকানা"
    assert len(pieces(text, gaps_for(text, বাজেট=0.55))) == 2
    assert pieces(text, gaps_for(text, অফিসের=0.55)) == [text]  # "the office's | address"


@pytest.mark.parametrize("text", [
    "আপনাকে অনেক ধন্যবাদ",
    "সময় দেওয়ার জন্য আপনাকে ধন্যবাদ",
    "সবাইকে ধন্যবাদ জানাই",
    "আমি মনে করি আমাদের যাওয়া উচিত",
    "আমি জানি না সে আসবে কিনা",
    "আশা করি আমাদের কাজ ভালো হবে",
    "লোকজন আস্তে আস্তে চলে গেল",
    "যখন বৃষ্টি হবে আমরা বাসায় থাকব",
    "বিজ্ঞানীরা বলছেন এই ওষুধ কাজ করে",
])
def test_whole_sentences_are_left_alone(text):
    assert pieces(text) == [text]


def test_thanks_stays_with_the_words_that_belong_to_it():
    assert pieces("আমি কাজটা দেখেছি আপনাকে অনেক ধন্যবাদ") == ["আমি কাজটা দেখেছি", "আপনাকে অনেক ধন্যবাদ"]


def test_a_very_long_piece_is_broken_at_its_best_point():
    text = ("গতকাল বিকেলে অফিসের সবাই মিলে নতুন প্রকল্প নিয়ে আলোচনা করেছে "
            "এবং আগামী মাসের শুরুতে সেই প্রকল্পের প্রথম অংশের কাজ চালু হবে")
    assert len(text.split()) > 15
    first, second = pieces(text)
    assert first.endswith("করেছে") and second.startswith("এবং")


def test_a_long_piece_with_no_good_point_is_not_broken():
    text = " ".join(["বড় টেবিল লাল চেয়ার"] * 6)
    assert pieces(text) == [text]


def test_breaks_the_model_wrote_are_kept():
    assert add_breaks("কাজ শেষ। আমি যাই।") == "কাজ শেষ। আমি যাই।"
    assert add_breaks("তুমি কেমন আছো? আমি ভালো আছি") == "তুমি কেমন আছো? আমি ভালো আছি।"


def test_speech_cut_off_in_mid_sentence_gets_no_break_at_the_end():
    assert add_breaks("আমরা কাল সকালে", at_end=False) == "আমরা কাল সকালে"
    assert add_breaks("") == ""


def test_wrong_number_of_gaps_falls_back_to_the_text():
    assert add_breaks("কাজটা হয়েছে এখন আমরা যাব", [0.1]) == "কাজটা হয়েছে। এখন আমরা যাব।"


WORDS = [Word("ক", 0.0, 1.0), Word("খ", 1.0, 2.0), Word("গ", 2.0, 3.0)]


@pytest.mark.parametrize(("pause", "expected"), [
    ((0.9, 1.3), [0.4, 0.0]),  # the border is inside the pause
    ((1.65, 1.95), [0.0, 0.3]),  # or just after it
    ((1.4, 1.6), [0.0, 0.0]),  # in the middle of a word: belongs to no border
])
def test_pauses_are_matched_to_word_borders(pause, expected):
    assert match_pauses(WORDS, [pause]) == pytest.approx(expected)


def test_matching_nothing():
    assert match_pauses([], [(0, 1)]) == [] and match_pauses(WORDS[:1], [(0, 1)]) == []
