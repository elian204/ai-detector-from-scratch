import argparse
import hashlib
import importlib.util
import json
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

import pytest

PROJECT_DIR = Path(__file__).resolve().parents[1]
SCRIPT_DIR = PROJECT_DIR / "scripts" / "21_pool-tradeoff"


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPT_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


judge = load("judge_pairs")
pools = load("score_pools")
stage1 = load("stage1_prepare")
freezer = load("freeze_plan")
addendum = load("addendum_splits")


@pytest.fixture(autouse=True)
def isolate_the_real_ledger(tmp_path, monkeypatch):
    """No test may write to the real spend ledger under ~/.cache."""
    monkeypatch.setattr(judge, "DEFAULT_LEDGER", tmp_path / "default-ledger.jsonl")


# ---------------------------------------------------------------- parsing

@pytest.mark.parametrize(
    ("reply", "documented", "strict"),
    [
        ("A", "A", "A"),
        ("**B**", "B", "B"),
        ("B.", "B", "B"),
        ("B)", "B", "B"),
        ("Answer: A", None, None),
        ("A is better because it is clearer.", "A", None),
        ("A tie is appropriate", "A", None),
        ("The two answers are identical, so neither is better. If I must pick: **A**", None, None),
        ("\n\n  **A**\nreason", "A", "A"),
        ("", None, None),
    ],
)
def test_letter_parsing(reply, documented, strict):
    assert judge.parse_letter(reply) == documented
    assert judge.strict_letter(reply) == strict


def test_winner_parsing():
    assert judge.parse_winner('{"winner":"tie"}') == "tie"
    assert judge.parse_winner('{"winner":"C"}') is None
    assert judge.parse_winner("not json") is None


# ---------------------------------------------------------------- both orders

@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ("A", "B", "x"),  # x in slot A, then x in slot B
        ("B", "A", "y"),
        ("A", "A", "tie"),  # slot preference, not a verdict
        ("B", "B", "tie"),
        (None, "B", "tie"),
        ("tie", "tie", "tie"),
    ],
)
def test_orders_outcome(first, second, expected):
    assert judge.orders_outcome(first, second) == expected


def test_high_side_is_read_from_the_canonical_outcome():
    assert judge.high_outcome("x", high_index=2, a_index=2) == "high"
    assert judge.high_outcome("x", high_index=5, a_index=2) == "low"
    assert judge.high_outcome("y", high_index=5, a_index=2) == "high"
    assert judge.high_outcome("tie", high_index=5, a_index=2) == "tie"


def test_wilson():
    assert judge.wilson(0, 0) == (None, None)
    low, high = judge.wilson(10, 20)
    assert low == pytest.approx(0.299, abs=1e-3)
    assert high == pytest.approx(0.701, abs=1e-3)


# ---------------------------------------------------------------- literal pair selection

def rows_for(prompt_id, scores, words):
    return [
        {
            "prompt_id": prompt_id,
            "pool_index": i,
            "z": z,
            "dbert": 0.5,
            "z_flat": z,
            "words": w,
            "text": f"answer {i}",
        }
        for i, (z, w) in enumerate(zip(scores, words))
    ]


def test_extremes_and_length_rule():
    rows = rows_for("p", [1, 2, 3, 4, 5, 6, 7, 8], [100] * 8)
    (high, low), reason, _ = pools.pair_for(rows, "z")
    assert (high["pool_index"], low["pool_index"], reason) == (7, 0, None)

    rows = rows_for("p", [1, 2, 3, 4, 5, 6, 7, 8], [100, 100, 100, 100, 100, 100, 100, 121])
    result, reason, _ = pools.pair_for(rows, "z")
    assert result is None and reason == "length"  # 121 / 100 > 1.2

    rows = rows_for("p", [1, 2, 3, 4, 5, 6, 7, 8], [100, 100, 100, 100, 100, 100, 100, 120])
    result, _, _ = pools.pair_for(rows, "z")
    assert result is not None  # exactly 1.2 passes


def test_tie_break_and_flags():
    # Rows are passed in reverse index order, so a stable score-only sort would
    # pick the wrong tied answer.
    rows = rows_for("p", [0, 5, 5, 3, 3, 3, 3, -4], [100] * 8)[::-1]
    (high, low), _, flags = pools.pair_for(rows, "z")
    assert high["pool_index"] == 2  # top tie goes to the highest index
    assert low["pool_index"] == 7
    assert flags["tied_extreme"] is True

    rows = rows_for("p", [0, 0, 5, 3, 3, 3, 3, 4], [100] * 8)[::-1]
    (high, low), _, flags = pools.pair_for(rows, "z")
    assert low["pool_index"] == 0  # bottom tie goes to the lowest index
    assert flags["tied_extreme"] is True


def test_reversed_selections_become_one_canonical_pair():
    rows = rows_for("p", [9, 0, 1, 1, 1, 1, 1, 1], [100] * 8)
    for r, d in zip(rows, [0.0, 1.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]):
        r["dbert"] = d  # DistilBERT ranks the same two answers the other way round
    pairs, summary = pools.freeze_pairs({"p": rows}, {"p": "q"})
    assert len(pairs) == 1
    pair = pairs[0]
    assert (pair["a_index"], pair["b_index"]) == (0, 1)
    assert pair["high_by_selection"]["z"] == 0
    assert pair["high_by_selection"]["distilbert"] == 1
    assert summary["z"]["pairs"] == summary["distilbert"]["pairs"] == 1


# ---------------------------------------------------------------- stage 1: primary pairs

def prow(index, z, words, dbert=0.5, z_flat=None):
    return {
        "prompt_id": "p",
        "pool_index": index,
        "z": z,
        "z_flat": z if z_flat is None else z_flat,
        "dbert": dbert,
        "words": words,
        "text": f"answer {index}",
    }


def test_primary_pair_picks_the_closest_non_passing_answer_in_band():
    rows = [
        prow(0, 3.0, 100),  # highest z, passing
        prow(1, 1.0, 105),  # also passing: never the low side
        prow(2, -2.0, 125),  # non-passing, 25 away, outside the 20% band
        prow(3, -4.0, 115),  # non-passing, 15 away
        prow(4, -5.0, 108),  # non-passing, 8 away: the closest
        prow(5, -6.0, 80),  # 20 away, still inside the band
        prow(6, -1.0, 140),
        prow(7, -3.0, 60),
    ]
    for ordering in (rows, rows[::-1]):
        (high, low), reason = stage1.primary_pair(ordering)
        assert (high["pool_index"], low["pool_index"], reason) == (0, 4, None)


def test_primary_band_is_anchored_on_the_high_answer_and_inclusive():
    # high = 100 words: 80 and 120 are inside, 79 and 121 are outside.
    for words, inside in ((80, True), (120, True), (79, False), (121, False)):
        result, _ = stage1.primary_pair([prow(0, 3.0, 100), prow(1, -1.0, words)])
        assert (result is not None) is inside
    # A longer high answer widens the band in words: 25 away is inside for 125.
    result, _ = stage1.primary_pair([prow(0, 3.0, 125), prow(1, -1.0, 100)])
    assert result is not None
    result, _ = stage1.primary_pair([prow(0, 3.0, 125), prow(1, -1.0, 99)])
    assert result is None


def test_primary_pair_ties_go_to_the_lower_pool_index():
    rows = [prow(0, 3.0, 100), prow(1, -1.0, 110), prow(2, -2.0, 90), prow(3, -3.0, 120)]
    for ordering in (rows, rows[::-1]):
        (_, low), _ = stage1.primary_pair(ordering)
        assert low["pool_index"] == 1  # 110 and 90 are both 10 away


def test_primary_pair_skips():
    result, reason = stage1.primary_pair([prow(i, -1.0 - i, 100) for i in range(8)])
    assert result is None and reason == "no passing answer"
    result, reason = stage1.primary_pair([prow(0, 2.0, 100), prow(1, -1.0, 300), prow(2, 1.0, 100)])
    assert result is None and "within 20%" in reason  # the only other non-passing answer is too far
    result, _ = stage1.primary_pair([prow(0, 2.0, 100), prow(1, -1.0, 0)])
    assert result is None  # an empty answer is not a valid partner
    # a zero-word high answer would put another empty answer inside its own band; it is still refused
    result, _ = stage1.primary_pair([prow(0, 2.0, 0), prow(1, -1.0, 0)])
    assert result is None
    # z exactly 0 is not passing: sigmoid(0) = 0.5 is not above 0.5.
    result, reason = stage1.primary_pair([prow(0, 0.0, 100), prow(1, -1.0, 100)])
    assert result is None and reason == "no passing answer"


def test_primary_pair_top_tie_goes_to_the_higher_index():
    rows = [prow(0, 2.0, 100), prow(1, 2.0, 100), prow(2, -1.0, 100)]
    for ordering in (rows, rows[::-1]):
        (high, _), _ = stage1.primary_pair(ordering)
        assert high["pool_index"] == 1


def test_build_primary_marks_the_distilbert_pass_and_uses_canonical_sides():
    rows = [prow(3, 2.0, 100, dbert=0.9), prow(1, -1.0, 100, dbert=0.1)]
    pairs, skipped = stage1.build_primary({"p": rows}, {"p": "q"})
    assert not skipped and len(pairs) == 1
    pair = pairs[0]
    assert (pair["a_index"], pair["b_index"]) == (1, 3)  # side a is the lower index
    assert pair["high_by_selection"] == {"primary": 3}
    assert pair["high_passes_distilbert"] is True
    rows[0]["dbert"] = 0.5  # exactly 0.5 does not pass
    pairs, _ = stage1.build_primary({"p": rows}, {"p": "q"})
    assert pairs[0]["high_passes_distilbert"] is False


def test_quartiles():
    assert stage1.quartiles([]) == {"n": 0, "q1": None, "median": None, "q3": None}
    assert stage1.quartiles([5])["median"] == 5
    result = stage1.quartiles([1, 2, 3, 4, 5])
    assert (result["q1"], result["median"], result["q3"]) == (2.0, 3.0, 4.0)


def test_joint_pass_requires_both_detectors_and_strict_inequalities():
    rows = [
        prow(0, 1.0, 100, dbert=0.9),  # passes z, flattened z and DistilBERT
        prow(1, 1.0, 100, dbert=0.1),  # passes z and flattened z only
        prow(2, -1.0, 100, dbert=0.9, z_flat=2.0),  # passes DistilBERT and flattened z only
        prow(3, 0.0, 100, dbert=0.9),  # z exactly 0: not passing
        prow(4, 1.0, 100, dbert=0.5),  # DistilBERT exactly 0.5: not passing
    ]
    counts = stage1.pass_counts({"p": rows})
    assert counts["z"]["answers_passing"] == 3  # rows 0, 1, 4
    assert counts["z_flat"]["answers_passing"] == 4  # rows 0, 1, 2, 4 (row 3 flattens to exactly 0)
    assert counts["distilbert"]["answers_passing"] == 3  # rows 0, 2, 3
    assert counts["joint_z_and_distilbert"]["answers_passing"] == 1  # row 0 only
    assert counts["joint_z_flat_and_distilbert"]["answers_passing"] == 2  # rows 0 and 2
    assert counts["joint_z_and_distilbert"]["prompts_with_at_least_one"] == 1


# ---------------------------------------------------------------- statistics

def test_tally_set_length_control_and_word_difference():
    def pair(pid, a_words, b_words):
        return {"pair_id": pid, "a_index": 0, "b_index": 1, "a_words": a_words, "b_words": b_words}

    pairs = [pair("1", 120, 100), pair("2", 100, 120), pair("3", 100, 100), pair("4", 130, 100)]
    members = [(p, 0) for p in pairs]  # high side is always index 0 (side a)
    outcomes = {"1": "x", "2": "y", "3": "tie", "4": "x"}
    result = judge.tally_set(members, lambda p: outcomes[p["pair_id"]])
    assert (result["high_wins"], result["low_wins"], result["ties"], result["decided"]) == (2, 1, 1, 3)
    assert result["win_rate"] == pytest.approx(2 / 3, abs=1e-4)
    longer = result["length_control"]["high_longer"]  # pairs 1 and 4: both high wins
    assert (longer["high_wins"], longer["low_wins"]) == (2, 0)
    shorter = result["length_control"]["high_shorter"]  # pair 2: a low win
    assert (shorter["high_wins"], shorter["low_wins"]) == (0, 1)
    assert result["length_control"]["equal_length"]["ties"] == 1
    assert result["mean_word_difference_high_minus_low"] == pytest.approx((20 - 20 + 0 + 30) / 4)
    assert result["mean_word_difference_among_decided"] == pytest.approx((20 - 20 + 30) / 3)


def test_tally_set_reads_the_high_side_from_either_canonical_side():
    pair = {"pair_id": "1", "a_index": 2, "b_index": 5, "a_words": 100, "b_words": 90}
    assert judge.tally_set([(pair, 5)], lambda p: "x")["low_wins"] == 1  # side a won, high is side b
    assert judge.tally_set([(pair, 2)], lambda p: "x")["high_wins"] == 1
    # the word difference follows the chosen high side
    assert judge.tally_set([(pair, 2)], lambda p: "x")["mean_word_difference_high_minus_low"] == 10
    assert judge.tally_set([(pair, 5)], lambda p: "x")["mean_word_difference_high_minus_low"] == -10


@pytest.mark.parametrize(
    ("rate", "upper", "label"),
    [
        (0.45, 0.60, "no meaningful penalty"),
        (0.50, 0.65, "no meaningful penalty"),
        (0.449, 0.60, "inconclusive"),
        (0.40, 0.55, "inconclusive"),
        (0.35, 0.49, "penalty"),
        (0.35, 0.50, "inconclusive"),  # the interval must exclude 50%
        (0.30, 0.52, "inconclusive"),
        (0.20, 0.35, "penalty"),
        (None, None, "inconclusive"),
    ],
)
def test_decision_rule(rate, upper, label):
    assert judge.classify_primary(rate, upper) == label


def test_combined_label_needs_both_judges_to_agree():
    assert judge.combine_labels(["penalty", "penalty"]) == "penalty"
    assert judge.combine_labels(["penalty", "inconclusive"]) == "inconclusive (judges differ)"
    assert judge.combine_labels(["no meaningful penalty", "penalty"]) == "inconclusive (judges differ)"


def test_cohens_kappa():
    def rows(pairs):
        return [{"a": x, "b": y} for x, y in pairs]

    assert judge.cohens_kappa(rows([("base", "base"), ("trained", "trained"), ("tie", "tie")]), "a", "b") == 1.0
    assert judge.cohens_kappa(rows([("base", "base")] * 5), "a", "b") is None  # expected agreement is 1
    data = [("trained", "trained")] * 20 + [("trained", "base")] * 5 + [("base", "trained")] * 10 + [("base", "base")] * 15
    assert judge.cohens_kappa(rows(data), "a", "b") == pytest.approx(0.4, abs=1e-4)  # textbook 2x2
    assert judge.cohens_kappa([], "a", "b") is None
    # a label that never occurs ("tie") must not break the three-label formula
    assert judge.cohens_kappa(rows([("base", "trained"), ("trained", "base")]), "a", "b") == -1.0


def test_base_rate_agreement_is_not_mistaken_for_kappa():
    stored = ["base"] * 35 + ["trained"] * 13 + ["tie"] * 2
    rows = [{"stored": s, "always": "base"} for s in stored]
    assert judge.agreement(rows, "always", "stored")["agreement"] == 0.7
    assert judge.agreement(rows, "always", "stored")["cohens_kappa_3_class"] == 0.0


def test_trained_rate_counts_decided_pairs_only():
    rows = [{"s": "trained"}] * 3 + [{"s": "base"}] * 7 + [{"s": "tie"}] * 5
    result = judge.trained_rate(rows, "s")
    assert (result["decided"], result["ties"], result["trained_win_rate"]) == (10, 5, 0.3)
    assert judge.trained_rate([{"s": "tie"}], "s")["trained_win_rate"] is None  # nothing decided


# ---------------------------------------------------------------- transports

class FakeTransport:
    """Replies are strings, or (text, stop_reason) tuples."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0
        self.anthropic_key = "sk-ant-secret"
        self.openai_key = None

    def scrub(self, text):
        return text.replace(self.anthropic_key, "[key]")

    def call(self, model, prompt):
        self.calls += 1
        reply = self.replies.pop(0)
        text, stop = reply if isinstance(reply, tuple) else (reply, "end_turn")
        payload = {
            "content": [{"type": "text", "text": text}],
            "usage": {"input_tokens": 1000, "output_tokens": 10},
            "stop_reason": stop,
            "model": model,
        }
        return 200, payload


class ContentTransport:
    """Picks the answer that contains GOOD, in each API's own reply shape."""

    def __init__(self, returned=None):
        self.prompts = defaultdict(list)
        self.returned = returned or {}
        self.anthropic_key = self.openai_key = "k"
        self.lock = threading.Lock()

    def scrub(self, text):
        return text

    def call(self, model, prompt):
        with self.lock:
            self.prompts[model].append(prompt)
        answer_a, answer_b = prompt.split("\n\nA: ", 1)[1].split("\n\nB: ", 1)
        good_a, good_b = "GOOD" in answer_a, "GOOD" in answer_b
        letter = "A" if good_a and not good_b else "B" if good_b and not good_a else None
        usage = {"input_tokens": 500, "output_tokens": 5}
        if model.startswith("gpt"):
            return 200, {
                "status": "completed",
                "output": [{"type": "message", "content": [{"type": "output_text", "text": letter or "Hard to say"}]}],
                "usage": usage,
                "model": self.returned.get(model, "gpt-5.5-2026-04-23"),
            }
        text = json.dumps({"winner": letter or "tie"}) if model == judge.SONNET else (letter or "Hard to say")
        return 200, {
            "content": [{"type": "text", "text": text}],
            "usage": usage,
            "stop_reason": "end_turn",
            "model": self.returned.get(model, model),
        }


def make_judge(tmp_path, replies, max_usd=1.0, namespace=""):
    return judge.Judge(
        FakeTransport(replies), tmp_path / "cache.json", max_usd, namespace=namespace, ledger_path=tmp_path / "ledger.jsonl"
    )


# ---------------------------------------------------------------- judge plumbing

def test_cache_prevents_a_second_paid_call(tmp_path):
    j = make_judge(tmp_path, ["A"])
    assert j.verdict("claude-opus-5-5", "prompt")[0] == "A"
    assert j.verdict("claude-opus-5-5", "prompt")[0] == "A"
    assert j.transport.calls == 1


def test_missing_letter_is_retried_once_with_a_fresh_call(tmp_path):
    j = make_judge(tmp_path, ["Hmm, hard to say.", "B"])
    assert j.verdict("claude-opus-5-5", "p")[0] == "B"
    assert j.transport.calls == 2
    j = make_judge(tmp_path / "other", ["no letter", "still none"])
    assert j.verdict("claude-opus-5-5", "p")[0] is None
    assert j.transport.calls == 2  # a second miss stays a parse failure


def test_long_preamble_does_not_hide_the_letter(tmp_path):
    reply = ("\n" * 500) + "B"  # longer than the 400-character audit copy
    j = make_judge(tmp_path, [reply])
    record = j.verdict_record("claude-opus-5-5", "p")
    assert record["letter"] == "B" and record["strict_letter"] == "B"
    assert len(record["text"]) == 400


def test_strict_letter_is_computed_before_truncation(tmp_path):
    # The first line is "A", then 450 spaces, then more prose. Cut at 400
    # characters it would read as a bare "A"; read whole it is not strict.
    reply = "A" + " " * 450 + "tie"
    j = make_judge(tmp_path, [reply])
    letter, strict = j.verdict("claude-opus-5-5", "p")
    assert (letter, strict) == ("A", None)


def test_incomplete_reply_is_not_a_verdict(tmp_path):
    j = make_judge(tmp_path, [("A", "max_tokens"), ("B", "end_turn")])
    assert j.verdict("claude-opus-5-5", "p")[0] == "B"  # first reply cut off, retried
    assert j.transport.calls == 2
    assert j.abnormal["claude-opus-5-5"] == 1


def test_missing_usage_is_counted_at_the_reservation_not_as_free(tmp_path):
    class NoUsage(FakeTransport):
        def call(self, model, prompt):
            return 200, {"content": [{"type": "text", "text": "A"}], "stop_reason": "end_turn"}

    j = judge.Judge(NoUsage([]), tmp_path / "c.json", 1.0, ledger_path=tmp_path / "ledger.jsonl")
    reserve = j.reserve_for("claude-opus-5-5", "p")
    with pytest.raises(RuntimeError, match="no usage"):
        j.verdict("claude-opus-5-5", "p")
    assert j.reserved == 0
    assert j.spent == pytest.approx(reserve)  # a 200 we cannot read was still billed
    assert ledger_kinds(tmp_path) == ["pending"]  # never settled or released, so it stays at its reservation
    assert ledger_total(tmp_path) == pytest.approx(reserve)


def test_a_timeout_is_counted_as_possibly_billed_and_not_retried(tmp_path):
    class TimesOut(FakeTransport):
        def call(self, model, prompt):
            self.calls += 1
            return judge.NETWORK_ERROR, {}

    j = judge.Judge(TimesOut([]), tmp_path / "c.json", 1.0, ledger_path=tmp_path / "ledger.jsonl")
    reserve = j.reserve_for("gpt-5.5", "p")
    with pytest.raises(RuntimeError):
        j.verdict("gpt-5.5", "p")
    assert j.transport.calls == 1
    assert j.spent == pytest.approx(reserve) and j.reserved == 0


def test_a_rejected_request_is_not_billed(tmp_path):
    class Rejects(FakeTransport):
        def call(self, model, prompt):
            return 400, {"error": {"type": "invalid_request_error", "message": "bad"}}

    j = judge.Judge(Rejects([]), tmp_path / "c.json", 1.0, ledger_path=tmp_path / "ledger.jsonl")
    with pytest.raises(RuntimeError):
        j.verdict("claude-opus-5-5", "p")
    assert j.spent == 0 and j.reserved == 0


def test_reservation_is_an_upper_bound_on_the_request_and_the_reply():
    prompt = "é" * 5000  # two bytes per character; real tokens can never exceed the byte count
    assert judge.REQUEST_OVERHEAD_TOKENS >= 2000  # room for a provider's structured-output instructions
    for model, (rate_in, rate_out) in judge.RATES.items():
        floor = ((len(prompt.encode("utf-8")) + judge.REQUEST_OVERHEAD_TOKENS) * rate_in + judge.MAX_OUTPUT_TOKENS * rate_out) / 1e6
        assert judge.Judge.reserve_for(model, prompt) == pytest.approx(floor)
        assert judge.Judge.reserve_for(model, "") > judge.MAX_OUTPUT_TOKENS * rate_out / 1e6  # more than the output alone


def test_cap_aborts_instead_of_inventing_ties(tmp_path):
    j = make_judge(tmp_path, ["A", "A"])
    reserve = j.reserve_for("claude-opus-5-5", "one")
    j.max_usd = reserve + 0.001  # room for one call, not for a second reservation
    j.verdict("claude-opus-5-5", "one")
    with pytest.raises(judge.CostCapReached):
        j.verdict("claude-opus-5-5", "two")
    assert j.transport.calls == 1
    assert j.reserved == 0  # nothing leaked from the first call


def test_the_cap_cannot_be_raised_above_the_hard_cap(tmp_path):
    j = make_judge(tmp_path, [], max_usd=1000.0)
    assert j.max_usd == judge.HARD_CAP_USD == 15.0


def test_the_cap_counts_spend_from_before_this_run(tmp_path):
    first = make_judge(tmp_path, ["A"])
    first.verdict("claude-opus-5-5", "one")
    spent_before = first.spent
    first.close()  # released, as a finished process would
    reserve = first.reserve_for("claude-opus-5-5", "two")
    # Without the baseline this cap would admit the second call (reserve < cap);
    # with it, spent_before + reserve > cap.
    cap = reserve + spent_before / 2
    second = judge.Judge(FakeTransport(["A"]), tmp_path / "cache.json", cap, ledger_path=tmp_path / "ledger.jsonl")
    assert second.baseline == pytest.approx(spent_before)
    with pytest.raises(judge.CostCapReached):
        second.verdict("claude-opus-5-5", "two")
    assert second.transport.calls == 0


def test_a_new_cache_path_cannot_reset_the_ledger_or_the_verdicts(tmp_path):
    first = make_judge(tmp_path, ["A"], namespace="freeze-1")
    first.verdict("claude-opus-5-5", "one")
    spent_before = first.spent
    first.close()
    # The same freeze with an empty cache would let paid verdicts be re-rolled: refused.
    with pytest.raises(SystemExit, match="missing from"):
        judge.Judge(
            FakeTransport([]), tmp_path / "other-cache.json", 1.0, namespace="freeze-1", ledger_path=tmp_path / "ledger.jsonl"
        )
    # A different freeze starts with its own cache, but the earlier spend still counts against the cap.
    second = judge.Judge(
        FakeTransport([]), tmp_path / "other-cache.json", 1.0, namespace="freeze-2", ledger_path=tmp_path / "ledger.jsonl"
    )
    assert second.baseline == pytest.approx(spent_before)


def test_a_cached_verdict_from_another_freeze_is_never_reused(tmp_path):
    first = make_judge(tmp_path, ["A"], namespace="freeze-1")
    first.verdict("claude-opus-5-5", "same prompt")
    first.close()
    second = judge.Judge(
        FakeTransport(["B"]), tmp_path / "cache.json", 1.0, namespace="freeze-2", ledger_path=tmp_path / "ledger.jsonl"
    )
    assert second.verdict("claude-opus-5-5", "same prompt")[0] == "B"  # a fresh paid call
    assert second.transport.calls == 1


def test_identical_concurrent_requests_make_one_paid_call(tmp_path):
    class Slow(FakeTransport):
        def call(self, model, prompt):
            time.sleep(0.05)
            return super().call(model, prompt)

    j = judge.Judge(Slow(["A", "A", "A", "A"]), tmp_path / "c.json", 1.0, ledger_path=tmp_path / "ledger.jsonl")
    results = []
    threads = [threading.Thread(target=lambda: results.append(j.verdict("claude-opus-5-5", "same")[0])) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results == ["A"] * 4
    assert j.transport.calls == 1


def test_concurrent_reservations_cannot_jointly_exceed_the_cap(tmp_path):
    class Slow(FakeTransport):
        def call(self, model, prompt):
            time.sleep(0.3)  # long enough that no call finishes while the others are deciding
            return super().call(model, prompt)

    j = judge.Judge(Slow(["A"] * 8), tmp_path / "c.json", 1.0, ledger_path=tmp_path / "ledger.jsonl")
    reserve = j.reserve_for("claude-opus-5-5", "p0")
    j.max_usd = reserve * 2.5  # room for two calls in flight, not three
    outcomes = []

    def run(i):
        try:
            j.verdict("claude-opus-5-5", f"p{i}")
            outcomes.append("ok")
        except judge.CostCapReached:
            outcomes.append("capped")

    threads = [threading.Thread(target=run, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert outcomes.count("ok") == 2
    assert outcomes.count("capped") == 4
    assert j.reserved == pytest.approx(0)
    assert j.transport.calls == 2


def test_cost_follows_the_published_rates(tmp_path):
    j = make_judge(tmp_path, ["A"])
    j.verdict("claude-opus-5-5", "p")
    assert j.spent == pytest.approx((1000 * 4 + 10 * 20) / 1e6)
    assert j.cache_total_usd == pytest.approx(j.spent)


def test_errors_never_contain_the_key(tmp_path, monkeypatch):
    transport = judge.Transport({"ANTHROPIC_API_KEY": "sk-ant-secret"})  # the real scrub
    monkeypatch.setattr(
        judge.Transport,
        "_once",
        lambda self, model, prompt: (
            400,
            {"error": {"type": "bad-sk-ant-secret", "message": "bad key sk-ant-secret"}},
        ),
    )
    j = judge.Judge(transport, tmp_path / "c.json", 1.0, ledger_path=tmp_path / "ledger.jsonl")
    with pytest.raises(RuntimeError) as error:
        j.verdict("claude-opus-5-5", "p")
    assert "sk-ant-secret" not in str(error.value)
    assert "[key]" in str(error.value)


def test_gpt_reads_the_final_message_and_flags_refusals_and_cutoffs():
    base = {"usage": {"input_tokens": 10, "output_tokens": 5}, "model": "gpt-5.5"}

    def message(text, kind="output_text"):
        return {"type": "message", "content": [{"type": kind, "text": text}]}

    done = {**base, "status": "completed", "output": [message("B")]}
    with_commentary = {**base, "status": "completed", "output": [message("Let me think. A is wordy."), message("B")]}
    refused = {**base, "status": "completed", "output": [message("no", "refusal")]}
    cut = {**base, "status": "incomplete", "output": [message("A")]}
    assert judge.extract("gpt-5.5", done)["complete"] is True
    assert judge.extract("gpt-5.5", with_commentary)["text"] == "B"
    assert judge.extract("gpt-5.5", refused)["complete"] is False
    assert judge.extract("gpt-5.5", cut)["complete"] is False


def test_anthropic_cache_tokens_are_billed_conservatively():
    payload = {
        "content": [{"type": "text", "text": "A"}],
        "stop_reason": "end_turn",
        "model": "claude-opus-5-5",
        "usage": {"input_tokens": 100, "output_tokens": 10, "cache_read_input_tokens": 1000, "cache_creation_input_tokens": 200},
    }
    fields = judge.extract("claude-opus-5-5", payload)
    assert fields["extra_input_equivalent"] == pytest.approx(
        1000 * judge.CACHE_READ_MULTIPLIER + 200 * judge.CACHE_WRITE_MULTIPLIER
    )
    assert judge.CACHE_WRITE_MULTIPLIER >= 2.0  # the 1-hour write rate, never undercounted


def test_network_errors_are_not_retried_but_server_errors_are(monkeypatch):
    monkeypatch.setattr(judge.time, "sleep", lambda _s: None)
    transport = judge.Transport({"ANTHROPIC_API_KEY": "k"})
    calls = []

    def timeout(self, model, prompt):
        calls.append(1)
        return judge.NETWORK_ERROR, {}

    monkeypatch.setattr(judge.Transport, "_once", timeout)
    assert transport.call("claude-opus-5-5", "p")[0] == judge.NETWORK_ERROR
    assert len(calls) == 1  # a timed-out request may have been billed

    calls.clear()

    def overloaded(self, model, prompt):
        calls.append(1)
        return 529, {}

    monkeypatch.setattr(judge.Transport, "_once", overloaded)
    assert transport.call("claude-opus-5-5", "p")[0] == 529
    assert len(calls) == 4


def test_a_second_process_cannot_share_the_cache(tmp_path):
    first = make_judge(tmp_path, [])
    with pytest.raises(SystemExit, match="Another process"):
        make_judge(tmp_path, [])
    del first


def test_model_ids_that_differ_from_october_are_flagged(tmp_path):
    j = make_judge(tmp_path, ["A"])
    j.verdict("claude-opus-5-5", "one")
    j.cache[j.key("gpt-5.5", "x", 0)] = {"requested": "gpt-5.5", "model": "gpt-5.5-2026-09-01", "cost_usd": 0.0}
    report = judge.model_id_report(j)
    assert report["claude-opus-5-5"]["differs_from_october"] == []
    assert report["gpt-5.5"]["differs_from_october"] == ["gpt-5.5-2026-09-01"]
    assert report["gpt-5.5"]["october_id"] == "gpt-5.5-2026-04-23"


# ---------------------------------------------------------------- smoke

def test_smoke_needs_a_clean_letter_b_from_one_attempt(tmp_path, capsys):
    j = make_judge(tmp_path, ["B"])
    judge.smoke(j, ["claude-opus-5-5"])
    assert "ok" in capsys.readouterr().out

    for number, reply in enumerate(("A", "B is correct because 4 is right", "I cannot decide")):
        bad = make_judge(tmp_path / f"bad{number}", [reply, "B"])
        with pytest.raises(SystemExit, match="smoke"):
            judge.smoke(bad, ["claude-opus-5-5"])
        assert bad.transport.calls == 1  # no retry rescues a bad smoke reply


# ---------------------------------------------------------------- freeze

def pair_dict(pair_id, a_text, b_text, a_words, b_words, high_by_selection, **extra):
    prompt_id, _, rest = pair_id.partition(":")
    a, _, b = rest.partition("-")
    return {
        "pair_id": pair_id,
        "prompt_id": prompt_id,
        "question": f"question {prompt_id}",
        "a_index": int(a),
        "b_index": int(b),
        "a_text": a_text,
        "b_text": b_text,
        "a_words": a_words,
        "b_words": b_words,
        "high_by_selection": high_by_selection,
        **extra,
    }


def setup_frozen(tmp_path, monkeypatch, secondary=None, primary=None, tamper=None, inputs=None):
    monkeypatch.setattr(judge, "OUT_DIR", tmp_path)
    monkeypatch.setattr(judge, "FREEZE_FILE", tmp_path / "freeze.json")
    monkeypatch.setattr(judge, "PROJECT_DIR", tmp_path)
    default = pair_dict("p:0-1", "x", "y", 1, 1, {})
    secondary = secondary if secondary is not None else [{**default, "high_by_selection": {"z": 0}}]
    primary = primary if primary is not None else [
        {**default, "high_by_selection": {"primary": 1}, "high_passes_distilbert": True}
    ]
    (tmp_path / "pairs.json").write_text(json.dumps(secondary))
    (tmp_path / "primary-pairs.json").write_text(json.dumps(primary))
    (tmp_path / "PLAN.md").write_text("plan")
    manifest = {"sha256": {n: hashlib.sha256((tmp_path / n).read_bytes()).hexdigest() for n in judge.FROZEN_FILES}}
    monkeypatch.setattr(judge, "EXPECTED_INPUTS", tuple(inputs or ()))
    manifest["runner_sha256"] = hashlib.sha256(judge.RUNNER_FILE.read_bytes()).hexdigest()
    if inputs:
        manifest["inputs_sha256"] = {}
        for name, text in inputs.items():
            (tmp_path / name).write_text(text)
            manifest["inputs_sha256"][name] = hashlib.sha256(text.encode()).hexdigest()
    (tmp_path / "freeze.json").write_text(json.dumps(manifest))
    if tamper:
        (tmp_path / tamper).write_text("changed after the freeze")


def test_runner_refuses_without_a_freeze(tmp_path, monkeypatch):
    monkeypatch.setattr(judge, "OUT_DIR", tmp_path)
    monkeypatch.setattr(judge, "FREEZE_FILE", tmp_path / "freeze.json")
    with pytest.raises(SystemExit, match="freeze"):
        judge.verify_freeze()


@pytest.mark.parametrize("name", ["pairs.json", "primary-pairs.json", "PLAN.md"])
def test_runner_refuses_if_any_frozen_file_changed(tmp_path, monkeypatch, name):
    setup_frozen(tmp_path, monkeypatch, tamper=name)
    with pytest.raises(SystemExit, match=name):
        judge.load_pairs()


def test_runner_refuses_if_an_input_file_changed(tmp_path, monkeypatch):
    setup_frozen(tmp_path, monkeypatch, inputs={"scores.json": "original"})
    judge.verify_freeze()  # intact
    (tmp_path / "scores.json").write_text("edited")
    with pytest.raises(SystemExit, match="scores.json"):
        judge.verify_freeze()


def test_a_pair_in_both_sets_is_merged_with_each_high_side_kept(tmp_path, monkeypatch):
    setup_frozen(tmp_path, monkeypatch)
    pairs, _ = judge.load_pairs()
    assert len(pairs) == 1
    assert pairs[0]["high_by_selection"] == {"z": 0, "primary": 1}
    assert pairs[0]["high_passes_distilbert"] is True


def test_conflicting_copies_of_one_pair_are_refused(tmp_path, monkeypatch):
    first = pair_dict("p:0-1", "x", "y", 1, 1, {"z": 0})
    second = pair_dict("p:0-1", "x CHANGED", "y", 1, 1, {"primary": 0}, high_passes_distilbert=True)
    setup_frozen(tmp_path, monkeypatch, secondary=[first], primary=[second])
    with pytest.raises(SystemExit, match="conflicting a_text"):
        judge.load_pairs()


def test_the_cache_namespace_changes_with_the_frozen_files_inputs_and_runner():
    def info(plan="a", scores="s", runner="r"):
        return {"sha256": {"PLAN.md": plan}, "inputs_sha256": {"pool-scores.json": scores}, "runner_sha256": runner}

    one = judge.protocol_namespace(info())
    assert one == judge.protocol_namespace(info())
    assert one != judge.protocol_namespace(info(plan="b"))
    assert one != judge.protocol_namespace(info(scores="t"))
    assert one != judge.protocol_namespace(info(runner="q"))


# ---------------------------------------------------------------- check 1 end to end

def check1_fixture(tmp_path, monkeypatch):
    p1 = pair_dict("p1:0-1", "GOOD answer one", "bad answer", 3, 2, {})
    p2 = pair_dict("p2:0-1", "bad", "GOOD answer here", 1, 3, {})
    p3 = pair_dict("p3:2-5", "plain one", "plain two", 2, 2, {})
    secondary = [
        {**p1, "high_by_selection": {"z": 0}},  # high = GOOD
        {**p2, "high_by_selection": {"z": 1}},  # the same physical pair as primary p2, opposite high side
        {**p3, "high_by_selection": {"distilbert": 5, "z_flat": 2}},  # neither answer is GOOD
    ]
    primary = [
        {**p1, "high_by_selection": {"primary": 0}, "high_passes_distilbert": True},
        {**p2, "high_by_selection": {"primary": 0}, "high_passes_distilbert": False},
    ]
    setup_frozen(tmp_path, monkeypatch, secondary=secondary, primary=primary)


def run_check1(tmp_path, transport):
    j = judge.Judge(transport, tmp_path / "cache.json", 5.0, ledger_path=tmp_path / "ledger.jsonl")
    return judge.check1(argparse.Namespace(workers=2, dry_run=False), j)


def test_check1_reads_each_set_from_its_own_high_side(tmp_path, monkeypatch):
    check1_fixture(tmp_path, monkeypatch)
    out = run_check1(tmp_path, ContentTransport())
    assert out["set_sizes"]["primary"] == 2
    for model in judge.CHECK1_JUDGES:
        primary = out["table"][f"primary|{model}|documented"]
        # p1: the high answer is GOOD and wins. p2: the primary high answer is the bad one and loses.
        assert (primary["high_wins"], primary["low_wins"], primary["ties"]) == (1, 1, 0)
        assert primary["win_rate"] == 0.5
        passes = out["table"][f"primary_high_passes_distilbert|{model}|documented"]
        fails = out["table"][f"primary_high_fails_distilbert|{model}|documented"]
        assert (passes["high_wins"], passes["low_wins"]) == (1, 0)
        assert (fails["high_wins"], fails["low_wins"]) == (0, 1)
        # the secondary z set reads p2 from the OTHER side, so the same verdict is a high win there
        secondary_z = out["table"][f"secondary_z|{model}|documented"]
        assert (secondary_z["high_wins"], secondary_z["low_wins"], secondary_z["ties"]) == (2, 0, 0)
        # p3 has no GOOD answer, so every judge ends in a tie
        for name in ("secondary_distilbert", "secondary_z_flat"):
            entry = out["table"][f"{name}|{model}|documented"]
            assert (entry["ties"], entry["decided"], entry["win_rate"]) == (1, 0, None)


def test_check1_length_control_and_decision_label(tmp_path, monkeypatch):
    check1_fixture(tmp_path, monkeypatch)
    out = run_check1(tmp_path, ContentTransport())
    opus = "claude-opus-5-5"
    primary = out["table"][f"primary|{opus}|documented"]
    assert primary["length_control"]["high_longer"]["high_wins"] == 1  # p1: 3 words vs 2
    assert primary["length_control"]["high_shorter"]["low_wins"] == 1  # p2: 1 word vs 3
    assert primary["mean_word_difference_high_minus_low"] == pytest.approx((1 + -2) / 2)
    # 1 win in 2 decided pairs is 50%, so the rule says no meaningful penalty for each judge
    assert out["primary_decision_rule"][opus]["label"] == "no meaningful penalty"
    assert out["primary_decision_rule"]["combined"] == "no meaningful penalty"
    assert out["primary_decision_rule"][opus]["decided"] == 2


def test_check1_records_and_flags_returned_model_ids(tmp_path, monkeypatch):
    check1_fixture(tmp_path, monkeypatch)
    out = run_check1(tmp_path, ContentTransport(returned={"gpt-5.5": "gpt-5.5-2026-09-09"}))
    assert out["model_ids"]["gpt-5.5"]["differs_from_october"] == ["gpt-5.5-2026-09-09"]
    assert out["model_ids"]["claude-opus-5-5"]["differs_from_october"] == []
    gpt_rows = [r for r in out["verdicts"] if r["model"] == "gpt-5.5"]
    assert all(set(r["returned_models"]) == {"gpt-5.5-2026-09-09"} for r in gpt_rows)


def test_check1_judges_each_physical_pair_once_per_judge_and_order(tmp_path, monkeypatch):
    check1_fixture(tmp_path, monkeypatch)
    transport = ContentTransport()
    run_check1(tmp_path, transport)
    # Three distinct physical pairs, two orders each. p1 and p2 get a letter at
    # once (2 calls each); p3 has no GOOD answer, so each order is retried once
    # (4 calls). p2 appears in both sets but is judged once.
    for model in judge.CHECK1_JUDGES:
        prompts = transport.prompts[model]
        assert len(prompts) == 2 + 2 + 4
        assert all(p.startswith(judge.EVAL_INSTRUCTION) for p in prompts)


# ---------------------------------------------------------------- item 2 end to end

def write_eval(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def eval_row(prompt_id, trained, base, stored):
    return {
        "prompt_id": prompt_id,
        "question": f"question {prompt_id}",
        "text": trained,
        "base_text": base,
        "words": len(trained.split()),
        "base_words": len(base.split()),
        "opus": {"outcome": stored},
    }


def item2_fixture(tmp_path, monkeypatch):
    def lines(rows):
        return "\n".join(json.dumps(r) for r in rows) + "\n"

    # The stored Opus outcome for v1 is "base" although the answer plainly favours
    # the trained side, so stored Opus and the fresh judges differ on exactly one pair.
    l9 = lines([
        eval_row("v1", "GOOD trained", "bad base", "base"),
        eval_row("v2", "", "GOOD base", "base"),  # the empty trained answer
    ])
    l7 = lines([
        eval_row("v3", "bad trained", "GOOD base", "base"),
        eval_row("v4", "plain trained", "plain base", "tie"),
    ])
    setup_frozen(tmp_path, monkeypatch, inputs={"l9.jsonl": l9, "l7.jsonl": l7})
    monkeypatch.setattr(judge, "CHECK_FILES", {"L9 step 20": tmp_path / "l9.jsonl", "L7 step 40": tmp_path / "l7.jsonl"})


def run_item2(tmp_path, transport):
    j = judge.Judge(transport, tmp_path / "cache.json", 5.0, ledger_path=tmp_path / "ledger.jsonl")
    return judge.item2(argparse.Namespace(workers=2, dry_run=False), j)


def test_item2_excludes_the_empty_answer_and_keeps_fresh_and_stored_opus_apart(tmp_path, monkeypatch):
    item2_fixture(tmp_path, monkeypatch)
    out = run_item2(tmp_path, ContentTransport())
    primary = out["summary"]["both runs|primary_without_empty_trained_answer"]
    with_empty = out["summary"]["both runs|with_empty_trained_answer"]
    assert (primary["pairs"], with_empty["pairs"]) == (3, 4)
    for who in ("sonnet", "opus_fresh"):
        rate = primary["trained_win_rate"][who]
        # v1 trained wins, v3 base wins, v4 is a tie
        assert (rate["trained_wins"], rate["base_wins"], rate["ties"], rate["decided"]) == (1, 1, 1, 2)
        assert rate["trained_win_rate"] == 0.5
        assert with_empty["trained_win_rate"][who]["base_wins"] == 2  # the empty answer loses to GOOD
    # stored Opus said base, base, tie: it never sees v1 as a trained win
    stored = primary["trained_win_rate"]["opus_stored"]
    assert (stored["trained_wins"], stored["base_wins"], stored["ties"]) == (0, 2, 1)
    agreement = primary["agreement"]
    assert agreement["sonnet_vs_opus_fresh"]["same_outcome"] == 3  # the two fresh judges agree everywhere
    assert agreement["sonnet_vs_opus_stored"]["same_outcome"] == 2  # both differ from stored on v1 only
    assert agreement["opus_fresh_vs_opus_stored_NOISE_CEILING"]["same_outcome"] == 2
    # substituting stored Opus for fresh Opus, or the reverse, would change these numbers
    assert agreement["sonnet_vs_opus_fresh"]["cohens_kappa_3_class"] == 1.0
    assert agreement["sonnet_vs_opus_stored"]["cohens_kappa_3_class"] < 1.0


def test_item2_reports_why_a_pair_did_not_count(tmp_path, monkeypatch):
    item2_fixture(tmp_path, monkeypatch)
    out = run_item2(tmp_path, ContentTransport())
    # v4 has no GOOD answer: Sonnet answers tie, Opus gives no letter
    assert out["audit"][judge.SONNET]["pairs_by_why"]["tie_verdict"] == 1
    assert out["audit"]["claude-opus-5-5"]["pairs_by_why"]["missing_letter"] == 1
    assert out["audit"][judge.SONNET]["pairs_by_why"]["decided"] == 3


def test_item2_uses_each_judges_own_instruction_and_both_orders(tmp_path, monkeypatch):
    item2_fixture(tmp_path, monkeypatch)
    transport = ContentTransport()
    run_item2(tmp_path, transport)
    sonnet_prompts = transport.prompts[judge.SONNET]
    opus_prompts = transport.prompts["claude-opus-5-5"]
    assert all(p.startswith(judge.SONNET_INSTRUCTION) for p in sonnet_prompts)
    assert all(p.startswith(judge.EVAL_INSTRUCTION) for p in opus_prompts)
    for prompts in (sonnet_prompts, opus_prompts):
        # v1: the trained answer is in slot A in one call and slot B in the other
        assert any("\n\nA: GOOD trained\n\nB: bad base" in p for p in prompts)
        assert any("\n\nA: bad base\n\nB: GOOD trained" in p for p in prompts)


# ---------------------------------------------------------------- ledger, locks, cap value

def ledger_lines(tmp_path):
    path = tmp_path / "ledger.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def ledger_kinds(tmp_path):
    return [entry["kind"] for entry in ledger_lines(tmp_path)]


def ledger_total(tmp_path):
    return sum(entry["cost_usd"] for entry in ledger_lines(tmp_path))


def test_a_successful_call_settles_the_ledger_to_its_real_cost(tmp_path):
    j = make_judge(tmp_path, ["A"])
    j.verdict("claude-opus-5-5", "p")
    assert ledger_kinds(tmp_path) == ["pending", "settle"]
    assert ledger_total(tmp_path) == pytest.approx(j.spent)  # reservation, then the correction to the real cost


def test_a_refused_request_releases_its_reservation(tmp_path):
    class Rejects(FakeTransport):
        def call(self, model, prompt):
            return 400, {"error": {"type": "invalid_request_error", "message": "bad"}}

    j = judge.Judge(Rejects([]), tmp_path / "c.json", 1.0, ledger_path=tmp_path / "ledger.jsonl")
    with pytest.raises(RuntimeError):
        j.verdict("claude-opus-5-5", "p")
    assert ledger_kinds(tmp_path) == ["pending", "release"]
    assert ledger_total(tmp_path) == pytest.approx(0)


@pytest.mark.parametrize("status", [judge.NETWORK_ERROR, judge.UNREADABLE])
def test_an_unreadable_or_lost_reply_stays_on_the_ledger_at_its_reservation(tmp_path, status):
    class Lost(FakeTransport):
        def call(self, model, prompt):
            return status, {}

    j = judge.Judge(Lost([]), tmp_path / "c.json", 1.0, ledger_path=tmp_path / "ledger.jsonl")
    reserve = j.reserve_for("claude-opus-5-5", "p")
    with pytest.raises(RuntimeError):
        j.verdict("claude-opus-5-5", "p")
    assert ledger_kinds(tmp_path) == ["pending"]
    assert j.spent == pytest.approx(reserve) and j.reserved == 0
    assert ledger_total(tmp_path) == pytest.approx(reserve)


def test_a_process_dying_mid_call_leaves_the_reservation_on_the_ledger(tmp_path):
    class Dies(FakeTransport):
        def call(self, model, prompt):
            raise KeyboardInterrupt  # not an Exception: the process is going away

    j = judge.Judge(Dies([]), tmp_path / "c.json", 1.0, ledger_path=tmp_path / "ledger.jsonl")
    reserve = j.reserve_for("gpt-5.5", "p")
    with pytest.raises(KeyboardInterrupt):
        j.verdict("gpt-5.5", "p")
    assert ledger_total(tmp_path) == pytest.approx(reserve)  # counted before the request left
    j.close()
    again = judge.Judge(FakeTransport([]), tmp_path / "c.json", 1.0, ledger_path=tmp_path / "ledger.jsonl")
    assert again.baseline == pytest.approx(reserve)  # and still counted after a restart


def test_an_unreadable_200_is_not_retried_or_cached(monkeypatch):
    monkeypatch.setattr(judge.time, "sleep", lambda _s: None)
    transport = judge.Transport({"ANTHROPIC_API_KEY": "k"})
    calls = []

    def unreadable(self, model, prompt):
        calls.append(1)
        return judge.UNREADABLE, {}

    monkeypatch.setattr(judge.Transport, "_once", unreadable)
    assert transport.call("claude-opus-5-5", "p")[0] == judge.UNREADABLE
    assert len(calls) == 1


def test_two_processes_cannot_spend_against_one_ledger_through_different_caches(tmp_path):
    first = make_judge(tmp_path, [])
    with pytest.raises(SystemExit, match="Another process"):
        judge.Judge(FakeTransport([]), tmp_path / "different-cache.json", 1.0, ledger_path=tmp_path / "ledger.jsonl")
    first.close()
    judge.Judge(FakeTransport([]), tmp_path / "different-cache.json", 1.0, ledger_path=tmp_path / "ledger.jsonl").close()


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 0, -1, "15"])
def test_a_cap_that_is_not_a_finite_positive_number_is_refused(tmp_path, bad):
    with pytest.raises(ValueError, match="finite positive"):
        make_judge(tmp_path, [], max_usd=bad)


# ---------------------------------------------------------------- freeze pins the runner and the inputs

def test_runner_refuses_if_the_runner_changed_since_the_freeze(tmp_path, monkeypatch):
    setup_frozen(tmp_path, monkeypatch)
    judge.verify_freeze()  # the frozen runner
    edited = tmp_path / "judge_pairs.py"
    edited.write_text(judge.RUNNER_FILE.read_text() + "\n# edited after the freeze\n")
    monkeypatch.setattr(judge, "RUNNER_FILE", edited)
    with pytest.raises(SystemExit, match="judge_pairs.py changed"):
        judge.verify_freeze()


def test_runner_refuses_if_a_required_input_is_not_pinned(tmp_path, monkeypatch):
    setup_frozen(tmp_path, monkeypatch)
    monkeypatch.setattr(judge, "EXPECTED_INPUTS", ("results/grpo-pool-tradeoff/pool-scores.json",))
    with pytest.raises(SystemExit, match="does not pin"):
        judge.verify_freeze()


def test_the_real_freeze_requires_the_scores_and_both_evaluation_files():
    assert "results/grpo-pool-tradeoff/pool-scores.json" in judge.EXPECTED_INPUTS
    assert "results/grpo-length-200-floor-w03/eval-step-0020.jsonl" in judge.EXPECTED_INPUTS
    assert "results/grpo-length-200-rank-t1/eval-step-0040.jsonl" in judge.EXPECTED_INPUTS


# ---------------------------------------------------------------- the command line

def test_dry_run_prints_the_projection_and_writes_nothing(tmp_path, monkeypatch, capsys):
    check1_fixture(tmp_path, monkeypatch)
    cache_dir = tmp_path / "cache-dir"
    monkeypatch.setattr(judge, "DEFAULT_CACHE_DIR", cache_dir)
    monkeypatch.setattr(judge, "DEFAULT_LEDGER", cache_dir / "ledger.jsonl")
    before = sorted(p.name for p in tmp_path.iterdir())
    monkeypatch.setattr(sys, "argv", ["judge_pairs.py", "check1", "--dry-run"])
    judge.main()
    assert "canonical_pairs" in capsys.readouterr().out
    assert not cache_dir.exists()  # no cache, no ledger, no lock file
    assert sorted(p.name for p in tmp_path.iterdir()) == before


def test_a_live_run_without_keys_stops_before_any_call(tmp_path, monkeypatch):
    check1_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(judge, "DEFAULT_CACHE_DIR", tmp_path / "cache-dir")
    monkeypatch.setattr(sys, "argv", ["judge_pairs.py", "check1", "--env-file", str(tmp_path / "missing.env")])
    with pytest.raises(SystemExit, match="No API key"):
        judge.main()
    assert not (tmp_path / "cache-dir").exists()


def test_a_nan_cap_on_the_command_line_is_refused(tmp_path, monkeypatch):
    check1_fixture(tmp_path, monkeypatch)
    env = tmp_path / "keys.env"
    env.write_text("ANTHROPIC_API_KEY=a\nOPENAI_API_KEY=b\n")
    monkeypatch.setattr(judge, "DEFAULT_CACHE_DIR", tmp_path / "cache-dir")
    monkeypatch.setattr(judge, "DEFAULT_LEDGER", tmp_path / "cache-dir" / "ledger.jsonl")
    monkeypatch.setattr(sys, "argv", ["judge_pairs.py", "check1", "--env-file", str(env), "--max-usd", "nan"])
    with pytest.raises(SystemExit, match="finite positive"):
        judge.main()


def test_the_command_line_has_no_way_to_change_the_cache_judges_or_skip_the_smoke_test(monkeypatch, capsys):
    for flag in ("--cache", "--judges", "--skip-smoke"):
        monkeypatch.setattr(sys, "argv", ["judge_pairs.py", "check1", flag, "x"])
        with pytest.raises(SystemExit):
            judge.main()
    capsys.readouterr()


# ---------------------------------------------------------------- reporting why a pair did not count

@pytest.mark.parametrize(
    ("letters", "why"),
    [
        (["A", "B"], "decided"),
        (["B", "A"], "decided"),
        (["A", "A"], "orders_disagree"),
        (["B", "B"], "orders_disagree"),
        (["A", None], "missing_letter"),
        ([None, None], "missing_letter"),
        (["tie", "tie"], "tie_verdict"),
        (["A", "tie"], "tie_verdict"),
    ],
)
def test_pair_breakdown(letters, why):
    assert judge.pair_breakdown(letters) == why


def test_check1_reports_missing_letters_apart_from_order_disagreements(tmp_path, monkeypatch):
    check1_fixture(tmp_path, monkeypatch)
    out = run_check1(tmp_path, ContentTransport())
    for model in judge.CHECK1_JUDGES:
        assert out["audit"][model]["pairs_by_why"] == {"decided": 2, "missing_letter": 1}  # p3 has no GOOD answer


# ---------------------------------------------------------------- freezing is one-way

def freezer_setup(tmp_path, monkeypatch):
    monkeypatch.setattr(freezer, "OUT_DIR", tmp_path)
    monkeypatch.setattr(freezer, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(freezer, "LEDGER", tmp_path / "ledger.jsonl")
    for name in freezer.FROZEN:
        (tmp_path / name).write_text(f"contents of {name}")
    monkeypatch.setattr(freezer, "INPUTS", ("in.json",))
    (tmp_path / "in.json").write_text("input")
    runner = tmp_path / "judge_pairs.py"
    runner.write_text("runner")
    for name in freezer.OTHER_SCRIPTS:
        (tmp_path / name).write_text(name)
    monkeypatch.setattr(freezer, "RUNNER", runner)


def test_freezing_pins_the_runner_and_refuses_to_overwrite(tmp_path, monkeypatch):
    freezer_setup(tmp_path, monkeypatch)
    freezer.main([])
    manifest = json.loads((tmp_path / "freeze.json").read_text())
    assert manifest["runner_sha256"] == hashlib.sha256(b"runner").hexdigest()
    assert set(manifest["sha256"]) == set(freezer.FROZEN)
    with pytest.raises(SystemExit, match="already exists"):
        freezer.main([])
    freezer.main(["--replace"])  # allowed while nothing has been spent or judged


def test_freezing_is_refused_once_money_was_spent_or_a_verdict_exists(tmp_path, monkeypatch):
    freezer_setup(tmp_path, monkeypatch)
    (tmp_path / "ledger.jsonl").write_text('{"cost_usd": 0.01}\n')
    with pytest.raises(SystemExit, match="paid calls"):
        freezer.main([])
    (tmp_path / "ledger.jsonl").write_text("")
    (tmp_path / "check1-verdicts.json").write_text("{}")
    with pytest.raises(SystemExit, match="results have been seen"):
        freezer.main(["--replace"])


def test_item2_parses_the_verified_bytes_not_whatever_is_on_disk_now(tmp_path, monkeypatch):
    monkeypatch.setattr(judge, "PROJECT_DIR", tmp_path)
    on_disk = tmp_path / "l9.jsonl"
    on_disk.write_text(json.dumps(eval_row("EDITED-AFTER-VERIFY", "x", "y", "base")) + "\n")
    monkeypatch.setattr(judge, "CHECK_FILES", {"L9 step 20": on_disk})
    verified = {"l9.jsonl": (json.dumps(eval_row("verified", "x", "y", "base")) + "\n").encode("utf-8")}
    pairs = judge.load_item2_pairs(verified)
    assert [p["prompt_id"] for p in pairs] == ["verified"]


# ---------------------------------------------------------------- retry policy, ordering, integrity, snapshot

@pytest.mark.parametrize("status", [500, 504, 408])
def test_ambiguous_server_statuses_are_not_retried_and_stay_counted(tmp_path, monkeypatch, status):
    monkeypatch.setattr(judge.time, "sleep", lambda _s: None)
    transport = judge.Transport({"ANTHROPIC_API_KEY": "k"})
    calls = []

    def ambiguous(self, model, prompt):
        calls.append(1)
        return status, {"error": {"type": "timeout_error", "message": "timed out"}}

    monkeypatch.setattr(judge.Transport, "_once", ambiguous)
    j = judge.Judge(transport, tmp_path / "c.json", 1.0, ledger_path=tmp_path / "ledger.jsonl")
    reserve = j.reserve_for("claude-opus-5-5", "p")
    with pytest.raises(RuntimeError):
        j.verdict("claude-opus-5-5", "p")
    assert len(calls) == 1  # never retried automatically
    assert ledger_kinds(tmp_path) == ["pending"] and ledger_total(tmp_path) == pytest.approx(reserve)


@pytest.mark.parametrize("status", [429, 502, 503, 529])
def test_refusals_before_generation_are_retried_and_then_released(tmp_path, monkeypatch, status):
    monkeypatch.setattr(judge.time, "sleep", lambda _s: None)
    transport = judge.Transport({"ANTHROPIC_API_KEY": "k"})
    calls = []

    def refuse(self, model, prompt):
        calls.append(1)
        return status, {"error": {"type": "overloaded_error", "message": "busy"}}

    monkeypatch.setattr(judge.Transport, "_once", refuse)
    j = judge.Judge(transport, tmp_path / "c.json", 1.0, ledger_path=tmp_path / "ledger.jsonl")
    with pytest.raises(RuntimeError):
        j.verdict("claude-opus-5-5", "p")
    assert len(calls) == 4
    assert ledger_kinds(tmp_path) == ["pending", "release"] and ledger_total(tmp_path) == pytest.approx(0)


def test_the_verdict_is_saved_before_the_ledger_settles(tmp_path):
    class DiesOnSettle(judge.Judge):
        def _ledger(self, model, cost, kind, key=None):
            if kind == "settle":
                raise KeyboardInterrupt  # the process dies after the verdict is saved
            super()._ledger(model, cost, kind, key)

    j = DiesOnSettle(FakeTransport(["A"]), tmp_path / "cache.json", 1.0, ledger_path=tmp_path / "ledger.jsonl")
    reserve = j.reserve_for("claude-opus-5-5", "p")
    with pytest.raises(KeyboardInterrupt):
        j.verdict("claude-opus-5-5", "p")
    j.close()
    assert ledger_kinds(tmp_path) == ["pending"]  # still counted at its reservation
    again = judge.Judge(FakeTransport([]), tmp_path / "cache.json", 1.0, ledger_path=tmp_path / "ledger.jsonl")
    assert again.baseline == pytest.approx(reserve)
    assert again.verdict("claude-opus-5-5", "p")[0] == "A"  # recovered from the cache
    assert again.transport.calls == 0  # nothing is paid for twice


def test_a_cache_missing_a_paid_verdict_is_refused(tmp_path):
    first = make_judge(tmp_path, ["A", "B"])
    first.verdict("claude-opus-5-5", "one")
    first.verdict("claude-opus-5-5", "two")
    first.close()
    cache = json.loads((tmp_path / "cache.json").read_text())
    cache.pop(next(iter(cache)))  # someone removes one verdict to get it re-judged
    (tmp_path / "cache.json").write_text(json.dumps(cache))
    with pytest.raises(SystemExit, match="missing from"):
        make_judge(tmp_path, [])
    # the refusal released its locks, so an intact cache can still be opened
    (tmp_path / "cache.json").unlink()
    with pytest.raises(SystemExit, match="missing from"):
        make_judge(tmp_path, [])


def test_the_integrity_check_only_looks_at_this_freezes_calls(tmp_path):
    first = make_judge(tmp_path, ["A"], namespace="freeze-1")
    first.verdict("claude-opus-5-5", "one")
    first.close()
    other = judge.Judge(
        FakeTransport([]), tmp_path / "other-cache.json", 1.0, namespace="freeze-2", ledger_path=tmp_path / "ledger.jsonl"
    )
    assert other.baseline > 0  # the money still counts, but freeze-1's verdicts are not freeze-2's business
    other.close()


def test_one_verified_snapshot_serves_the_whole_run(tmp_path, monkeypatch):
    check1_fixture(tmp_path, monkeypatch)
    info = judge.verify_freeze()

    def refuse_to_verify_again():
        raise AssertionError("the freeze was verified a second time")

    monkeypatch.setattr(judge, "verify_freeze", refuse_to_verify_again)
    j = judge.Judge(ContentTransport(), tmp_path / "cache.json", 5.0, ledger_path=tmp_path / "ledger.jsonl")
    out = judge.check1(argparse.Namespace(workers=2, dry_run=False), j, info)
    assert out["set_sizes"]["primary"] == 2


def test_freezing_is_refused_while_a_judge_holds_the_ledger_lock(tmp_path, monkeypatch):
    freezer_setup(tmp_path, monkeypatch)
    running = judge.Judge(FakeTransport([]), tmp_path / "cache.json", 1.0, ledger_path=tmp_path / "ledger.jsonl")
    with pytest.raises(SystemExit, match="judge process is running"):
        freezer.main([])
    running.close()
    freezer.main([])  # fine once the judge has finished


def test_item2_also_uses_the_one_verified_snapshot(tmp_path, monkeypatch):
    item2_fixture(tmp_path, monkeypatch)
    info = judge.verify_freeze()

    def refuse_to_verify_again():
        raise AssertionError("the freeze was verified a second time")

    monkeypatch.setattr(judge, "verify_freeze", refuse_to_verify_again)
    j = judge.Judge(ContentTransport(), tmp_path / "cache.json", 5.0, ledger_path=tmp_path / "ledger.jsonl")
    out = judge.item2(argparse.Namespace(workers=2, dry_run=False), j, info)
    assert out["summary"]["both runs|primary_without_empty_trained_answer"]["pairs"] == 3


# ---------------------------------------------------------------- addendum splits

def split_pair(pair_id, high_index, high_text, low_text, high_scores, low_scores, a_index=0, b_index=1):
    a_text, b_text = (high_text, low_text) if high_index == a_index else (low_text, high_text)
    return {
        "pair_id": pair_id,
        "a_index": a_index,
        "b_index": b_index,
        "a_text": a_text,
        "b_text": b_text,
        "a_words": 3,
        "b_words": 2,
        "high_by_selection": {"primary": high_index},
        "scores": {
            "high": dict(zip(("z", "z_flat", "dbert"), high_scores)),
            "low": dict(zip(("z", "z_flat", "dbert"), low_scores)),
        },
    }


@pytest.mark.parametrize(
    ("high_text", "low_text", "expected"),
    [
        ("plain", "plain", True),
        ("has **bold** here", "plain", False),
        ("plain", "has **bold** here", False),
        ("*italic* only", "__underline__", True),  # one asterisk or an underscore is not bold
        ("unclosed ** marker", "plain", False),  # the declared test is the two characters
    ],
)
def test_no_bold_split(high_text, low_text, expected):
    pair = split_pair("p", 0, high_text, low_text, (1, 1, 0.9), (-1, -1, 0.1))
    assert addendum.in_no_bold(pair) is expected


@pytest.mark.parametrize(
    ("high", "low", "expected"),
    [
        ((1.0, 1.0, 0.9), (-1.0, -1.0, 0.1), True),
        ((0.0, 1.0, 0.9), (-1.0, -1.0, 0.1), False),  # high z exactly 0 does not pass
        ((1.0, 1.0, 0.5), (-1.0, -1.0, 0.1), False),  # high DistilBERT exactly 0.5 does not pass
        ((1.0, 0.0, 0.9), (-1.0, -1.0, 0.1), False),  # high flattened z exactly 0 does not pass
        ((1.0, 1.0, 0.9), (0.0, -1.0, 0.1), True),  # low z exactly 0 fails (z <= 0)
        ((1.0, 1.0, 0.9), (-1.0, -1.0, 0.5), True),  # low DistilBERT exactly 0.5 fails
        ((1.0, 1.0, 0.9), (-1.0, 0.1, 0.1), False),  # low passes flattened z: not a clean contrast
        ((1.0, 1.0, 0.9), (-1.0, -1.0, 0.6), False),  # low passes DistilBERT
    ],
)
def test_clean_contrast_split(high, low, expected):
    assert addendum.in_clean_contrast(split_pair("p", 0, "x", "y", high, low)) is expected


def addendum_setup(tmp_path, monkeypatch):
    clean = (1.0, 1.0, 0.9), (-1.0, -1.0, 0.1)
    mixed = (1.0, 1.0, 0.9), (-1.0, 0.5, 0.1)
    pairs = [
        split_pair("p1:0-1", 0, "plain high", "plain low", *clean),  # no bold, clean; high is side a
        split_pair("p2:0-1", 1, "**bold** high", "plain low", *clean),  # bold; high is side b
        split_pair("p3:0-1", 0, "plain high", "plain low", *mixed),  # no bold, not clean
    ]
    monkeypatch.setattr(addendum, "OUT_DIR", tmp_path)
    monkeypatch.setattr(addendum, "SPLITS_FILE", tmp_path / "addendum-splits.json")
    monkeypatch.setattr(addendum, "REPORT_FILE", tmp_path / "addendum-splits-report.json")
    (tmp_path / "primary-pairs.json").write_text(json.dumps(pairs))
    return pairs


def test_declare_lists_the_exact_members(tmp_path, monkeypatch):
    addendum_setup(tmp_path, monkeypatch)
    declared, digest = addendum.declare()
    assert declared["pair_ids"]["no_bold"] == ["p1:0-1", "p3:0-1"]
    assert declared["pair_ids"]["clean_contrast"] == ["p1:0-1", "p2:0-1"]
    assert declared["sizes"] == {"no_bold": 2, "clean_contrast": 2} and declared["in_both"] == 1
    assert digest == hashlib.sha256((tmp_path / "addendum-splits.json").read_bytes()).hexdigest()


def test_report_reads_each_pair_from_its_own_high_side_per_judge(tmp_path, monkeypatch):
    addendum_setup(tmp_path, monkeypatch)
    addendum.declare()
    # canonical outcome x = side a won. p1: high is a, a wins (high win). p2: high is b, a wins (low win).
    # p3: high is a, tie.
    outcomes = {"p1:0-1": "x", "p2:0-1": "x", "p3:0-1": "tie"}
    rows = [
        {"pair_id": pid, "model": model, "outcome": out, "strict_outcome": out}
        for pid, out in outcomes.items()
        for model in addendum.load_runner().CHECK1_JUDGES
    ]
    (tmp_path / "check1-verdicts.json").write_text(json.dumps({"verdicts": rows}))
    result = addendum.report()
    for model in addendum.load_runner().CHECK1_JUDGES:
        whole = result["table"][f"all_primary|{model}|documented"]
        assert (whole["high_wins"], whole["low_wins"], whole["ties"]) == (1, 1, 1)
        no_bold = result["table"][f"no_bold|{model}|documented"]  # p1 (high win) and p3 (tie)
        assert (no_bold["high_wins"], no_bold["low_wins"], no_bold["ties"], no_bold["pairs"]) == (1, 0, 1, 2)
        clean = result["table"][f"clean_contrast|{model}|documented"]  # p1 (high win) and p2 (low win)
        assert (clean["high_wins"], clean["low_wins"], clean["ties"]) == (1, 1, 0)
        assert clean["win_rate"] == 0.5 and "length_control" in clean
    assert "no decision-rule label" in result["note"]  # descriptive only
