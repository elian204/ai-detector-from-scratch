import importlib.util
import sys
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


# ---------------------------------------------------------------- parsing

@pytest.mark.parametrize(
    ("reply", "documented", "strict"),
    [
        ("A", "A", "A"),
        ("**B**", "B", "B"),
        ("B.", "B", "B"),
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
    # canonical side a has pool index 2, side b has pool index 5
    assert judge.high_outcome("x", high_index=2, a_index=2) == "high"
    assert judge.high_outcome("x", high_index=5, a_index=2) == "low"
    assert judge.high_outcome("y", high_index=5, a_index=2) == "high"
    assert judge.high_outcome("tie", high_index=5, a_index=2) == "tie"


def test_wilson():
    assert judge.wilson(0, 0) == (None, None)
    low, high = judge.wilson(10, 20)
    assert low == pytest.approx(0.299, abs=1e-3)
    assert high == pytest.approx(0.701, abs=1e-3)


# ---------------------------------------------------------------- pair selection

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


# ---------------------------------------------------------------- judge plumbing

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


def make_judge(tmp_path, replies, max_usd=1.0):
    return judge.Judge(FakeTransport(replies), tmp_path / "cache.json", max_usd)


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
    reply = "A" + (" and more" * 100)  # prose after the letter, past 400 characters
    j = make_judge(tmp_path, [reply])
    letter, strict = j.verdict("claude-opus-5-5", "p")
    assert (letter, strict) == ("A", None)


def test_incomplete_reply_is_not_a_verdict(tmp_path):
    j = make_judge(tmp_path, [("A", "max_tokens"), ("B", "end_turn")])
    assert j.verdict("claude-opus-5-5", "p")[0] == "B"  # first reply cut off, retried
    assert j.transport.calls == 2
    assert j.abnormal["claude-opus-5-5"] == 1


def test_missing_usage_is_refused_not_counted_as_free(tmp_path):
    class NoUsage(FakeTransport):
        def call(self, model, prompt):
            return 200, {"content": [{"type": "text", "text": "A"}], "stop_reason": "end_turn"}

    j = judge.Judge(NoUsage([]), tmp_path / "c.json", 1.0)
    with pytest.raises(RuntimeError, match="no usage"):
        j.verdict("claude-opus-5-5", "p")
    assert j.reserved == 0  # the reservation was released


def test_cap_aborts_instead_of_inventing_ties(tmp_path):
    j = make_judge(tmp_path, ["A", "A"])
    reserve = j.reserve_for("claude-opus-5-5", "one")
    j.max_usd = reserve + 0.001  # room for one call, not for a second reservation
    j.verdict("claude-opus-5-5", "one")
    with pytest.raises(judge.CostCapReached):
        j.verdict("claude-opus-5-5", "two")
    assert j.transport.calls == 1
    assert j.reserved == 0  # nothing leaked from the first call


def test_reservation_covers_the_worst_case_reply():
    for model, (rate_in, rate_out) in judge.RATES.items():
        floor = judge.MAX_OUTPUT_TOKENS * rate_out / 1e6
        assert judge.Judge.reserve_for(model, "x") > floor


def test_a_second_process_cannot_share_the_cache(tmp_path):
    first = make_judge(tmp_path, [])
    with pytest.raises(SystemExit, match="Another process"):
        judge.Judge(FakeTransport([]), tmp_path / "cache.json", 1.0)
    del first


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


def test_cost_follows_the_published_rates(tmp_path):
    j = make_judge(tmp_path, ["A"])
    j.verdict("claude-opus-5-5", "p")
    assert j.spent == pytest.approx((1000 * 4 + 10 * 20) / 1e6)
    assert j.cache_total_usd == pytest.approx(j.spent)


def test_errors_never_contain_the_key(tmp_path, monkeypatch):
    # The real Transport.scrub is used, not a fake.
    transport = judge.Transport({"ANTHROPIC_API_KEY": "sk-ant-secret"})
    monkeypatch.setattr(
        judge.Transport,
        "_once",
        lambda self, model, prompt: (
            400,
            {"error": {"type": "bad-sk-ant-secret", "message": "bad key sk-ant-secret"}},
        ),
    )
    j = judge.Judge(transport, tmp_path / "c.json", 1.0)
    with pytest.raises(RuntimeError) as error:
        j.verdict("claude-opus-5-5", "p")
    assert "sk-ant-secret" not in str(error.value)
    assert "[key]" in str(error.value)


def test_gpt_refusal_and_cutoff_are_incomplete():
    base = {"usage": {"input_tokens": 10, "output_tokens": 5}, "model": "gpt-5.5"}
    done = {**base, "status": "completed", "output": [{"type": "message", "content": [{"type": "output_text", "text": "A"}]}]}
    refused = {**base, "status": "completed", "output": [{"type": "message", "content": [{"type": "refusal", "text": "no"}]}]}
    cut = {**base, "status": "incomplete", "output": [{"type": "message", "content": [{"type": "output_text", "text": "A"}]}]}
    assert judge.extract("gpt-5.5", done)["complete"] is True
    assert judge.extract("gpt-5.5", refused)["complete"] is False
    assert judge.extract("gpt-5.5", cut)["complete"] is False


def test_anthropic_cache_tokens_are_billed():
    payload = {
        "content": [{"type": "text", "text": "A"}],
        "stop_reason": "end_turn",
        "model": "claude-opus-5-5",
        "usage": {"input_tokens": 100, "output_tokens": 10, "cache_read_input_tokens": 1000, "cache_creation_input_tokens": 200},
    }
    fields = judge.extract("claude-opus-5-5", payload)
    assert fields["extra_input_equivalent"] == pytest.approx(1000 * 0.1 + 200 * 1.25)
