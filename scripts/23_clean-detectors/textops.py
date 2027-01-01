"""Text operations shared by every script of the clean-detector study.

One rule runs through this file: an operation never looks at the label. Whatever is done
to a human text is done to an AI text by the same call.
"""

import re

CLOSERS = "\"'”’»)]}*_`"
TERMINAL = ".!?…"
ABBREVIATIONS = {
    "al", "approx", "art", "ca", "cf", "ch", "chap", "co", "corp", "dept", "dr", "ed", "eds",
    "eq", "eqs", "esp", "est", "etc", "fig", "figs", "gen", "gov", "inc", "jr", "ltd", "mr",
    "mrs", "ms", "mt", "no", "nos", "p", "pp", "prof", "ref", "refs", "rep", "rev", "sec",
    "sect", "sen", "sr", "st", "suppl", "tab", "univ", "viz", "vol", "vols", "vs", "e.g", "i.e",
    "u.s", "u.k", "u.n", "a.m", "p.m", "ph.d", "resp", "sp", "spp", "var", "capt", "col", "lt", "messrs",
}


def ends_sentence(word, next_word=None):
    """Does this whitespace-delimited word close a sentence?

    With `next_word`, a period only counts when the next word can open a sentence, so
    "Fig. 2", "e.g. the", "J. Smith" and "3.5" do not split. Without it (end of text) only
    the final mark is checked.
    """
    core = word.rstrip(CLOSERS)
    if not core or core[-1] not in TERMINAL:
        return False
    if next_word is None:
        return True
    opener = next_word.lstrip("\"'“‘«([{*_`#-")
    if opener and opener[0].islower():
        return False
    if core[-1] != ".":
        return True
    stem = core.rstrip(".").lstrip("\"'“‘«([{*_`").lower()
    if stem in ABBREVIATIONS:
        return False
    if len(stem) == 1 and stem.isalpha() and stem != "i":  # an initial, "J. Smith"
        return False
    if stem.isdigit() and len(stem) <= 2:  # a list number, "2. Next item"
        return False
    return True


def word_spans(text):
    return [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]


def sentence_word_ranges(text):
    """[(first_word, last_word_exclusive)] over whitespace words. A blank line also ends one."""
    spans = word_spans(text)
    ranges, start = [], 0
    for i, (a, b) in enumerate(spans):
        last = i + 1 == len(spans)
        following = None if last else text[spans[i + 1][0] : spans[i + 1][1]]
        gap = "" if last else text[b : spans[i + 1][0]]
        if last or "\n\n" in gap or ends_sentence(text[a:b], following):
            ranges.append((start, i + 1))
            start = i + 1
    return ranges


def slice_words(text, first, last):
    """Words first..last-1 with the original characters, spacing included, between them."""
    spans = word_spans(text)
    if first >= last:
        return ""
    return text[spans[first][0] : spans[last - 1][1]]


def starts_lowercase(text):
    return bool(re.match(r"[a-z]", text))


def lacks_final_punctuation(text):
    """The rule in the finding: no . ! ? at the end, closing quotes and brackets allowed."""
    return not re.search(r"[.!?][\"'”’)\]]*$", text)


def ends_mid_sentence(text):
    """Looser on closers than the rule above: markdown marks and an ellipsis also count as an end."""
    core = text.rstrip().rstrip(CLOSERS)
    return not core or core[-1] not in TERMINAL


def cut_offsets(text, minimum=5):
    """Character offsets of a cut that drops at least `minimum` words from each end.

    It keeps dropping until both ends sit inside a sentence: the new first word is lowercase and does
    not follow a closing mark, and the new last word has no mark of any kind after it. None if under
    20 words would be left.
    """
    spans = word_spans(text)
    words = [text[a:b] for a, b in spans]
    n = len(words)
    first = minimum
    while first < n and not (words[first][0].islower() and not ends_mid_mark(words[first - 1])):
        first += 1
    last = n - minimum
    while last > first and not words[last - 1][-1].isalnum():
        last -= 1
    return (spans[first][0], spans[last - 1][1]) if last - first >= 20 else None


def ends_mid_mark(word):
    """A closing sentence mark at the end of this word, whatever comes next."""
    return word.rstrip(CLOSERS)[-1:] in tuple(TERMINAL)


def cut_both_ends(text, minimum=5):
    offsets = cut_offsets(text, minimum)
    return text[slice(*offsets)] if offsets else None


def drop_first_and_last_sentence(text):
    ranges = sentence_word_ranges(text)
    if len(ranges) < 3:
        return None
    return slice_words(text, ranges[1][0], ranges[-2][1])


HTML_TAGS = "i|b|u|em|strong|sub|sup|p|br|a|code|pre|ul|ol|li|h[1-6]|span|div|table|tr|td|th|tbody|thead|blockquote|img|hr|small|body|html|head|section|article|content"


def canonicalise(text):
    """One surface form for both classes: single spaces, straight quotes, no markdown marks.

    The human corpus was extracted from pages and PDFs and the AI corpus was not, so spacing around
    punctuation, blank lines, markdown and quote style say where a text came from, not who wrote it.
    Word choice, punctuation choice (em dashes included) and sentence shape are left alone.
    """
    text = re.sub(r"(?m)^\s*```.*$", " ", text)
    text = re.sub(r"(?m)^\s*#{1,6}\s+", "", text)
    text = re.sub(r"(?m)^\s*(?:[-*•–]|>)\s+", "", text)
    text = re.sub(r"(?m)^\s*(?:[-*_]\s*){3,}$", " ", text)
    text = re.sub(rf"</?(?:{HTML_TAGS})(?:\s[^<>]{{0,200}})?/?>", "", text, flags=re.I)
    for mark in (r"\*{1,3}", "_{1,2}"):  # only paired emphasis: 2*10, x_{1} and snake_case stay as they are
        text = re.sub(rf"(?<![\w*_\\])({mark})(?=[^\s*_])([^*_\n]{{1,300}}?)(?<=\S)\1(?![\w*_])", r"\2", text)
    text = text.replace("`", "")
    text = text.translate(str.maketrans({"“": '"', "”": '"', "„": '"', "‘": "'", "’": "'", "…": "...", "\u200b": None, "\ufeff": None, "\u00ad": None}))
    text = " ".join(text.split())
    # One spelling of the em dash; using one is style and stays. "--help" and "i--" are not dashes.
    text = re.sub(r" ?— ?| -- |(?<=[A-Za-z,.;:!?\"'])--(?=[A-Za-z\"'])", "—", text)
    text = re.sub(r"\(\s*[,;.\s]*\)|\[\s*[,;\s]*\]", " ", text)
    text = re.sub(r"\s+([,;:?%)\]}]|!(?!=)|\.(?!\w))", r"\1", text)
    text = re.sub(r"([(\[{])\s+", r"\1", text)
    text = re.sub(r"(?<=\w) ?/ ?(?=\w)", "/", text)
    return " ".join(text.split())


def sentence_window(text, target, rng):
    """A random run of whole sentences, among those within 4% of the length closest to `target`."""
    ranges = sentence_word_ranges(text)
    runs = []
    for i in range(len(ranges)):
        for j in range(i, len(ranges)):
            n = ranges[j][1] - ranges[i][0]
            runs.append((abs(n - target), ranges[i][0], ranges[j][1]))
            if n > target:
                break
    allowed = max(min(runs)[0], 0.04 * target)
    _, first, last = rng.choice([r for r in runs if r[0] <= allowed])
    return slice_words(text, first, last)


def crop_pair(a, b, side, rng):
    """Cut the same number of words off one end of two texts, inside the outer sentence of both."""
    ends = []
    for text in (a, b):
        ranges = sentence_word_ranges(text)
        first, last = ranges[0] if side == "start" else ranges[-1]
        ends.append(last - first)
    if min(ends) < 4:
        return None
    k = rng.randint(1, min(ends) - 1)
    return tuple(slice_words(t, k, len(t.split())) if side == "start" else slice_words(t, 0, len(t.split()) - k) for t in (a, b))


def trim_to_whole_sentences(text):
    """Drop a last sentence that never finishes. The start of a generated text is its real start."""
    ranges = sentence_word_ranges(text)
    while ranges and ends_mid_sentence(slice_words(text, *ranges[-1])):
        ranges.pop()
    return slice_words(text, 0, ranges[-1][1]) if ranges else ""


def mostly_latin(text):
    """False for text that drifted into another script, which small base models do."""
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and sum(c < "\u0250" for c in letters) >= 0.97 * len(letters)


# A new letter, question or answer that starts after a finished sentence. The first group may start anywhere,
# the second only on a new line. "Our correspondent continues:" is still the same answer.
NEXT_ITEM = re.compile(
    r"""(?<=[.!?"'”’)\]*])\s+[*_#"]*(?:
        (?:A|An|The|Another|One|Our)\s(?:\w+\s)?(?:reader|correspondent|columnist|editor)\s(?:then\s|also\s)?(?:asks|writes|replies|responds|answers|queries|wonders|says)\b[^\n.!?]{0,40}:
      | From\sthe\sletters\spage
    ) | (?<=[.!?"'”’)\]*])[ \t]*\n\s*[*_#"]*(?:
        (?:Q|A|Question|Answer|Reader|Correspondent|Editor|Response|Title|From|To|Re)\s?\d{0,2}[*_]*:
      | (?:A|An|The|Another|One|Our)\s(?:\w+\s)?(?:reader|correspondent|columnist|editor|question)\b(?![^\n:]*(?:continu|conclud|adds|goes on))[^\n.!?]{0,60}:
      | Dear\s(?:Sir|Editor|Madam|Mr|Ms|Mrs|Dr|[A-Z])
    )""", re.X)


def end_at_next_item(raw):
    """The raw answer up to the first new letter or question that follows a complete sentence."""
    for m in NEXT_ITEM.finditer(raw):
        before = raw[: m.start()].rstrip()
        if before and not ends_mid_sentence(before):
            return before
    return raw
