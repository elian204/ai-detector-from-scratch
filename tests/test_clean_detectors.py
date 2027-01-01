"""Text operations of the clean-detector study."""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "23_clean-detectors"))

import textops as t

TEXT = (
    "The first sentence opens the passage here. Dr. Smith measured 3.5 volts in Fig. 2 of the paper. "
    "A third sentence keeps the text going for a while longer. Then a fourth one adds several more ordinary words to it. "
    "The last sentence closes the passage properly."
)


def test_sentences_ignore_abbreviations_numbers_and_list_marks():
    assert len(t.sentence_word_ranges(TEXT)) == 5
    assert len(t.sentence_word_ranges("1. First item here. 2. Second item here.")) == 2


def test_sentence_ranges_cover_every_word_once():
    ranges = t.sentence_word_ranges(TEXT)
    assert [w for a, b in ranges for w in range(a, b)] == list(range(len(TEXT.split())))


def test_cut_both_ends_leaves_both_ends_inside_a_sentence():
    cut = t.cut_both_ends(TEXT)
    assert cut in TEXT
    assert t.starts_lowercase(cut) and t.ends_mid_sentence(cut)
    assert TEXT.index(cut) > 0 and not TEXT.endswith(cut)


def test_drop_first_and_last_sentence():
    inner = t.drop_first_and_last_sentence(TEXT)
    assert inner.startswith("Dr. Smith") and inner.endswith("words to it.")
    assert t.drop_first_and_last_sentence("One. Two.") is None


def test_canonicalise_removes_collection_traces_and_is_stable():
    raw = "## Head\n\n- **Bold** item , and *it* ( see ) “q” 5 % g / L .\n\nNext — one -- two--three ( , ) `end` _so_ <i>x</i>."
    clean = t.canonicalise(raw)
    assert clean == 'Head Bold item, and it (see) "q" 5% g/L. Next—one—two—three end so x.'
    assert t.canonicalise(clean) == clean


def test_canonicalise_leaves_code_and_maths_alone():
    for text in ("2*10 and a*b*c", "x_{1} + snake_case_name", "if x<y and z>w", "with --help", "i-- or x != y", "a .net app"):
        assert t.canonicalise(text) == text


def test_pair_crops_cut_the_same_words_from_the_asked_end():
    other = " ".join(["Some opening words stand here first.", "The middle one stays.", "Some closing words stand here last."])
    n, m = len(TEXT.split()), len(other.split())
    for seed in range(30):
        for side in ("start", "end"):
            a, b = t.crop_pair(TEXT, other, side, random.Random(seed))
            assert n - len(a.split()) == m - len(b.split()) > 0
            assert (TEXT.endswith(a) and "Dr. Smith" in a) if side == "start" else (TEXT.startswith(a) and "words to it." in a)


def test_cut_offsets_with_repeated_text():
    text = "We walked home and it was late in the day. " * 8
    first, last = t.cut_offsets(text.strip())
    assert 0 < first < 40 and last > len(text) - 80


def test_window_is_whole_sentences_near_the_target():
    for seed in range(20):
        window = t.sentence_window(TEXT, 22, random.Random(seed))
        assert window in TEXT and window.endswith(".")
        assert abs(len(window.split()) - 22) <= 6


def test_trim_drops_only_an_unfinished_tail():
    assert t.trim_to_whole_sentences("One is done. Two is done. Three is not") == "One is done. Two is done."
    assert t.trim_to_whole_sentences("nothing finishes") == ""


def test_window_can_pick_every_run_within_the_tolerance():
    sentence = lambda n, w: " ".join([w.capitalize()] + [w] * (n - 1)) + "."
    text = " ".join([sentence(99, "aa"), sentence(100, "bb"), sentence(102, "cc")])
    seen = {t.sentence_window(text, 100, random.Random(s))[0] for s in range(40)}
    assert seen == {"A", "B", "C"}


def step2():
    import importlib

    return importlib.import_module("12_step2_score"), importlib.import_module("13_step2_tables")


def sentences(n, words=10):
    return " ".join(f"Sentence {'abcdefghijklmnopqrstuvwxyz'[i % 26]}{i} has " + " ".join(f"w{i}x{j}" for j in range(words - 4)) + " end." for i in range(n))


def test_step2_shape_records_what_was_cut():
    score, _ = step2()
    count = lambda text: len(text.split())
    full = score.shape(sentences(20), False, count)
    assert full["finished"] and full["words"] == 200 and full["cut_by"] is None and not full["thrown_out"]
    long = score.shape(sentences(40), False, count)
    assert (long["words"], long["cut_by"], long["ended_itself"], long["over_300"], long["finished"]) == (300, "length rule", True, True, False)
    capped = score.shape(sentences(20) + " And then it", True, count)
    assert (capped["words"], capped["cut_by"], capped["ended_itself"], capped["unfinished_tail"]) == (200, "token limit", False, True)
    assert score.shape(sentences(20) + " And then it", False, count)["cut_by"] == "unfinished last sentence"
    assert score.shape(sentences(5), False, count)["thrown_out"] == "under 150 words"
    assert score.shape("", False, count)["thrown_out"] == "empty"
    assert score.shape(sentences(30), False, lambda t: 2 * count(t))["over_511_tokens"]


def test_step2_loop_and_second_item():
    score, _ = step2()
    assert not score.is_loop(sentences(20)) and score.is_loop("the cat sat on the mat today and " * 20)
    assert score.SECOND_ITEM.search("That is all. A reader asks: why?") and not score.SECOND_ITEM.search("Our correspondent replies: yes.")


def test_step2_bootstrap_and_cut_mark():
    _, tables = step2()
    assert tables.boot([0] * 200, [2] * 200)["ci"] == [0, 0.0183]
    c = tables.boot([1, 0] * 100, [2] * 200)
    assert c["rate"] == 0.25 and c["ci"][0] < 0.25 < c["ci"][1]
    raw = "# Head\n\n" + sentences(40).replace("Sentence b1 ", "**Sentence** b1 ")
    text = " ".join(t.canonicalise(raw).split()[:101])
    marked = tables.mark({"raw": raw, "text": text, "words": 101})
    assert t.canonicalise(marked.split(" **[CUT]**")[0]) == text


def test_a_new_letter_ends_the_answer_only_after_a_complete_sentence():
    answer = "Cats purr for many reasons. Some are simple."
    for tail in ("\n\nA reader asks: Why do dogs bark?", " A reader asks: Why?", "\nQ: Next one?", "\n\nFrom the letters page of a magazine", "\n\nDear Sir, I write"):
        assert t.end_at_next_item(answer + tail) == answer
    for same in ("\n\nOur correspondent continues: They also rest.", "\n\nA reader once told me so.", "\n\nAnswers vary a lot."):
        assert t.end_at_next_item(answer + same) == answer + same
    assert t.end_at_next_item('He said “yes.”\n\nA reader asks: Why?') == 'He said “yes.”'
    assert t.end_at_next_item("He wondered what\nQ: this is") == "He wondered what\nQ: this is"
    assert t.end_at_next_item("A reader asks: first? No.") == "A reader asks: first? No."
