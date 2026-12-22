"""Sentence breaks. The Bengali speech model writes almost no punctuation, and the translation model loses
whole sentences without it, so "।" is added here from pauses in the speech and signs in the text.

Only "।" is ever added. The words are never changed.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

from .transcriber import Word

SHORT_PAUSE = 0.3  # seconds: a break if the text agrees. Alone it is not enough, because people hesitate
LONG_PAUSE = 0.5  # a break by itself, unless the words around it clearly belong together...
LONG_PAUSE_AFTER = 4  # ...or fewer words than this came before it: "In the early days... clothes were"
MATCH_WITHIN = 0.2  # a pause belongs to the nearest gap between words, if it is this near
LONG_PIECE = 15  # words: a longer piece is also broken at its best remaining point
SHORTEST_SIDE = 3  # words that must be left on each side of such a break

# How strongly the text suggests a break between two words.
NEVER = -1
NONE = 0
JOINED = 1  # two statements joined by "and", "because", "which"...: break only if the piece is too long
LIKELY = 2  # a verb that can end a sentence: break if there is also a pause
CLEAR = 3  # break even with no pause


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)  # some Bengali letters can be stored in two ways


def _set(words: str) -> frozenset[str]:
    return frozenset(_nfc(words).split())


# Words that usually start a new sentence.
ALWAYS_STARTS = _set("সুতরাং এছাড়া এছাড়াও তাছাড়া তাছাড়াও অতএব যাইহোক")
STARTS_AFTER_VERB = _set("এখন তাই কিন্তু তবে তারপর তারপরে এরপর এরপরে আচ্ছা প্রথমে অবশ্য ফলে আশা চলো চলুন")
SUBJECTS = _set("""আমি আমরা আমার আমাদের আমাকে তুমি তোমরা তোমার তোমাদের আপনি আপনারা আপনার আপনাদের সে তারা তিনি তাঁরা
    তার তাদের এটা এটি এটাই এগুলো সেটা সেটি ওটা এখানে সেখানে ওখানে এই আজ আজকে কাল গতকাল আগামীকাল এবার""")

# Words that belong to what is beside them.
CANNOT_START = _set("যে কিনা কি না নি নাই নাকি তো ও বা ছাড়া জন্য জন্যে পর্যন্ত থেকে দিয়ে নিয়ে মতো মত সাথে সঙ্গে হিসেবে হিসাবে")
CANNOT_END = _set("""এবং আর ও বা অথবা যে কিন্তু তবে যদি যখন যেমন কারণ একটি একটা এক এই সেই ওই ঐ কোন কোনো খুব খুবই বেশ অনেক প্রতি সব
    আমার তোমার আপনার তার তাঁর আমি আমরা তুমি আপনি সে তারা তিনি জন্য জন্যে সুতরাং তাই""")
AND = _set("এবং আর অথবা কিন্তু")
CARRIES_ON = AND | _set("যা যার যারা যাদের যাতে যেখানে যখন যদি যদিও যেমন যেটা যেহেতু কারণ বরং এমন কেননা")
RELATIVE = _set("""যখন যদি যদিও যেটা যেটি যেগুলো যা যারা যাদের যাকে যেখানে যেহেতু যেমন যত যতক্ষণ
    কিভাবে কীভাবে কেন কোথায় কখন কে কি কী""")  # also questions inside a statement: "how it works, that we must see"

# Verbs that can end a sentence.
_VERB_ENDINGS = re.compile(_nfc(
    r".(চ্ছি|চ্ছে|চ্ছেন|চ্ছো|চ্ছ|ছি|ছে|ছেন|ছো|ছ|ছিল|ছিলো|ছিলাম|ছিলেন|ছিলে|বে|বেন|বো|লাম|লেন|তাম|তেন)$"))
_NOT_VERBS = _set("""কাছে পিছে গাছে মাছে নিচে নাচে তবে কবে সবে অভাবে স্বভাবে হিসাবে নইলে সালাম আসসালাম কলাম ইসলাম গোলাম কিছু মাছ গাছ
    উচ্ছে কচ্ছ স্বচ্ছ বিভাবে নামাম""")
_ADVERB = _nfc("ভাবে")  # "well", "how": looks like a verb ending, but is not one
FINITE = _set("""আছে আছি আছেন আছো ছিল ছিলো ছিলাম ছিলেন নেই নয় হবে হলো হল হয়েছে গেল গেলো এলো এল দিল দিলো নিল নিলো করল করলো বলল বললো
    করব করবো যাব যাবো দেব দিব দেবো দিবো নেব নিব খাব আসব আসবো দেখব দেখবো বলব বলবো থাকব পারব পারবো হয় যায় পারি পারে পারেন চাই চায়
    চান যাই করি করেন করো করছো থাকি থাকে থাকেন লাগে দেয় নেয় পায় জানি জানে জানেন হয়নি করিনি হইছে করতেছি করতেছে হইতেছে""")
MAYBE_FINITE = _set("করে বলে দেখে রাখে আসে শেষ")  # "does", but also "having done"
NOT_WORDS = _set("না নি নাই")  # these follow the verb: "does not"
WHETHER = _nfc("কিনা")  # so does this
# These verbs often lead into another statement: "I hope [that] our recording is going well".
_LEADS_ON = _set("মনে আশা দেখা শোনা বোঝা জানা")
_LEADS_ON_VERBS = _set("""জানি জানে জানেন ভাবছি বলছি দেখছি চাই চাচ্ছি বলেছি বলেছেন বলেছে
    বলছেন বলছে বলেন জানাচ্ছেন জানিয়েছেন জানিয়েছে ভাবছেন ভাবছে""")

# Phrases that stand alone.
THANKS = ("ধন্যবাদ", "থ্যাংক ইউ", "থ্যাঙ্ক ইউ", "থ্যাংকস", "শুভ সকাল", "শুভ সন্ধ্যা", "শুভ রাত্রি", "আল্লাহ হাফেজ", "খোদা হাফেজ")
_THANKS = tuple(tuple(_nfc(p).split()) for p in THANKS)
_ALL_RIGHT = tuple(_nfc("ঠিক আছে").split())
THANKS_BEFORE = _set("""অনেক অসংখ্য হাজার আন্তরিক বিশেষ আবার আবারও এবং ও আর জন্য জন্যে এজন্য সেজন্য থেকে আপনাকে আপনাদের তোমাকে
    তোমাদের তাদের সকলকে সবাইকে সবার""")
THANKS_AFTER = _set("""জানাই জানাচ্ছি জানাতে জানিয়ে জানান জানিয়েছেন জানাব জানাবো দিয়ে দিচ্ছি দিতে দিই দেই দেব দিব দিলাম দেন দিয়েছেন
    আপনাকে আপনাদের আপনাদেরকে তোমাকে তোমাদের সবাইকে সকলকে স্যার ভাই ও এবং""")

_ENDED = tuple("।॥?!")
_CASE_ENDINGS = _set("র ের কে টা টি টার টির তে য় ে")


def match_pauses(words: Sequence[Word], pauses: Sequence[tuple[float, float]]) -> list[float]:
    """The length of the pause between each word and the next, or 0."""
    gaps = [0.0] * max(len(words) - 1, 0)
    for start, end in pauses:
        # The speech model gives the silence to one of the two words, so their border is in or near the pause.
        far = [max(start - w.start, w.start - end, 0.0) for w in words[1:]]
        if far and min(far) <= MATCH_WITHIN:
            nearest = far.index(min(far))
            gaps[nearest] = max(gaps[nearest], end - start)
    return gaps


def _is_verb(word: str) -> bool:
    if word in FINITE:
        return True
    return word not in _NOT_VERBS and not word.endswith(_ADVERB) and bool(_VERB_ENDINGS.search(word))


def _starts_with(words: list[str], at: int, phrase: tuple[str, ...]) -> bool:
    return at >= 0 and tuple(words[at : at + len(phrase)]) == phrase


def _thanks(words: list[str], after: int) -> int | None:
    """The sign from a phrase such as "thank you" beside the gap after words[after], or None."""
    before, nxt = words[after], words[after + 1]
    for phrase in _THANKS:
        if _starts_with(words, after + 1 - len(phrase), phrase):  # the phrase has just ended
            return NEVER if nxt in THANKS_AFTER else CLEAR
        for inside in range(1, len(phrase)):
            if _starts_with(words, after + 1 - inside, phrase):
                return NEVER
        # The phrase starts next, perhaps after "to you", "many" and so on, which belong to it.
        at = after + 1
        while at < len(words) - 1 and words[at] in THANKS_BEFORE:
            at += 1
        if _starts_with(words, at, phrase):
            if before in THANKS_BEFORE or before in CANNOT_END or before.endswith((_nfc("ের"), _nfc("কে"))):
                return NEVER
            return CLEAR if at == after + 1 or _ends_statement(words, after) else NONE
    return None


def _ends_statement(words: list[str], at: int) -> bool:
    if words[at] in NOT_WORDS and at:
        return _is_verb(words[at - 1]) or words[at - 1] in MAYBE_FINITE
    return _is_verb(words[at])


def text_sign(words: list[str], after: int, piece_start: int = 0) -> int:
    """How strongly the text suggests a break after words[after]. The current sentence began at piece_start."""
    word, nxt = words[after], words[after + 1]
    thanks = _thanks(words, after)
    if thanks is not None:
        return thanks
    if nxt in CANNOT_START or word in CANNOT_END or word.endswith(_nfc("ের")):
        return NEVER
    if _starts_with(words, after - 1, _ALL_RIGHT) and after - 1 == piece_start:
        return NEVER if nxt in AND else CLEAR  # "All right." at the start, but not "everything is all right"
    if nxt in ALWAYS_STARTS:
        return CLEAR
    # "The name is X. X is..." and "This is a test. The test..."
    if nxt.startswith(word) and len(word) >= 3:
        if (after and words[after - 1] == _nfc("নাম")) or (len(word) >= 4 and nxt[len(word):] in _CASE_ENDINGS):
            return CLEAR

    if word == _nfc("শেষ") and nxt in SUBJECTS:  # "My test is finished. I..."
        return CLEAR
    verb, maybe = _ends_statement(words, after), word in MAYBE_FINITE
    if word == WHETHER and after and nxt not in AND:
        return LIKELY
    if not verb and not maybe:
        return NONE
    if nxt in CARRIES_ON:
        return JOINED
    if verb and nxt in STARTS_AFTER_VERB:
        return CLEAR
    at = after - 1 if word in NOT_WORDS else after  # the verb itself: "know", in "do not know"
    leads_on = words[at] in _LEADS_ON_VERBS or (at and words[at - 1] in _LEADS_ON)
    if leads_on:
        return NONE
    if verb and nxt in SUBJECTS:
        relative = any(w in RELATIVE for w in words[piece_start : after + 1])  # "when it rains, I..."
        return LIKELY if relative else CLEAR
    return LIKELY


def _break_long(words: list[str], gaps: Sequence[float], start: int, end: int, breaks: set[int]) -> None:
    """Break words[start:end] at its best points until no piece is too long, or no good point is left."""
    if end - start <= LONG_PIECE:
        return
    best = None
    for i in range(start + SHORTEST_SIDE - 1, end - SHORTEST_SIDE):
        sign = text_sign(words, i, start)
        certain = sign >= JOINED and words[i] not in MAYBE_FINITE
        if certain or (sign != NEVER and gaps[i] >= SHORT_PAUSE):
            strength = sign + (2 if gaps[i] >= SHORT_PAUSE else 0)
            rank = (strength, gaps[i], -abs(i + 1 - (start + end) / 2))  # then the most even split
            best = max(best, (rank, i)) if best else (rank, i)
    if best:
        at = best[1]
        breaks.add(at)
        _break_long(words, gaps, start, at + 1, breaks)
        _break_long(words, gaps, at + 1, end, breaks)


def add_breaks(text: str, gaps: Sequence[float] | None = None, at_end: bool = True) -> str:
    """Add "।" to Bengali text where sentences end.

    `gaps` is the pause after each word except the last, from match_pauses(). Without it, only the text is
    used. `at_end` is False when the speech was cut off in mid-sentence.
    """
    original = text.split()
    if not original:
        return text
    if gaps is None or len(gaps) != len(original) - 1:
        gaps = [0.0] * (len(original) - 1)
    ended = {i for i, w in enumerate(original) if w.endswith(_ENDED)}  # the model does write some
    words = [_nfc(w).strip(",;:।॥?!\"'") for w in original]

    breaks: set[int] = set()
    piece = 0
    for i, gap in enumerate(gaps):
        if i in ended:
            piece = i + 1
            continue
        sign = text_sign(words, i, piece)
        long_pause = gap >= LONG_PAUSE and sign != NEVER and i + 1 - piece >= LONG_PAUSE_AFTER
        if sign == CLEAR or (sign == LIKELY and gap >= SHORT_PAUSE) or long_pause:
            breaks.add(i)
            piece = i + 1

    edges = sorted(breaks | ended | {len(words) - 1})
    start = 0
    for edge in edges:
        _break_long(words, gaps, start, edge + 1, breaks)
        start = edge + 1
    if at_end:
        breaks.add(len(words) - 1)
    return " ".join(w + "।" if i in breaks and i not in ended else w for i, w in enumerate(original))


_SENTENCE_END = re.compile(r"(?<=[।॥?!])\s*|(?<=\.)\s+")
_TITLE = re.compile(r"(?:^|[\s(])(?:Mr|Mrs|Ms|Dr|Prof|Md|ড|ডা|মো|মোঃ)\.$")


def split_sentences(text: str) -> list[str]:
    """Split at । ॥ ? ! (with or without a following space) and at '.' followed by a space."""
    out: list[str] = []
    for piece in (s.strip() for s in _SENTENCE_END.split(text) if s and s.strip()):
        if out and _TITLE.search(out[-1]):
            out[-1] += " " + piece  # "Dr. Rahman" is one sentence, not two
        else:
            out.append(piece)
    return out


def bengali_full_stop(sentence: str) -> str:
    """End a Bengali sentence with '।' instead of '.', leaving '...' and dots inside it alone."""
    return re.sub(r"(?<![.\s])\s*\.([\"'”’)]*)$", r"।\1", sentence.rstrip())
