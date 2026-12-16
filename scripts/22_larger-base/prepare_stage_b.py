#!/usr/bin/env python3
"""Stage B preparation: the 4B primary pairs, the fallback pairs, and the declared splits.

No judge, no model, no training. Reads the scored 4B pool (`results/grpo-pool-4b/pool-scores.jsonl`)
and writes, into `results/grpo-pool-4b/judging/`:

  primary-pairs.json   the pairs the frozen 0.6B rule gives on the 4B pool, built by the
                       unchanged `stage1_prepare.build_primary`. Must equal the stage-A
                       candidate file once its NOT_FROZEN marker is removed.
  pairs.json           the fallback pairs (the runner's second pair file). Its pairs carry the
                       selection key "z", so the unchanged runner reports them in its
                       `secondary_z` row; here that row means "fallback".
  splits.json          the exact membership of every descriptive split of the primary set.

Fallback rule. For each prompt that has a passing answer (raw z > 0) but no primary pair,
take its highest-z passing answer that has a partner, using the same partner rule as the
primary set: the non-passing (z <= 0), non-empty answer closest in word count, within 20% of
the chosen answer's word count (|diff| <= 0.2 x words); a tie goes to the lower pool index.
By construction the prompt's highest-z answer had no partner, so a fallback high answer is
never its prompt's highest-z answer. A prompt with no such answer stays out.

Single-block and multi-line. An answer is single-block if its stripped text contains no newline
character, and multi-line otherwise.
"""

import importlib.util
import json
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR / "scripts" / "21_pool-tradeoff"))
import stage1_prepare as st1  # noqa: E402  (the unchanged primary-pair builder)

_spec = importlib.util.spec_from_file_location("addendum_splits", PROJECT_DIR / "scripts" / "21_pool-tradeoff" / "addendum_splits.py")
addendum = importlib.util.module_from_spec(_spec)
sys.modules["addendum_splits"] = addendum
_spec.loader.exec_module(addendum)  # the 0.6B addendum's own no-bold and clean-contrast definitions

POOL_DIR = PROJECT_DIR / "results" / "grpo-pool-4b"
STAGE_DIR = POOL_DIR / "judging"

SPLIT_DEFINITIONS = {
    "same_layout": "both answers are single-block, or both are multi-line",
    "both_single_block": "neither answer's stripped text contains a newline character",
    "both_multi_line": "both answers' stripped texts contain a newline character",
    "different_layout": "one answer is single-block and the other multi-line",
    "high_single_vs_low_multi": "the high answer is single-block and the low answer multi-line",
    "high_multi_vs_low_single": "the high answer is multi-line and the low answer single-block",
    "no_bold": "neither answer contains the two characters '**'",
    "clean_contrast": (
        "the high answer has z > 0, flattened z > 0 and DistilBERT > 0.5; "
        "the low answer has z <= 0, flattened z <= 0 and DistilBERT <= 0.5"
    ),
    "high_passes_distilbert": "the high answer has DistilBERT P(human) > 0.5",
    "high_fails_distilbert": "the high answer has DistilBERT P(human) <= 0.5",
    "high_longer": "the high answer has more words than the low answer",
    "high_shorter": "the high answer has fewer words than the low answer",
    "equal_length": "the two answers have the same number of words",
}


def load_scored(path=POOL_DIR / "pool-scores.jsonl"):
    """prompt_id -> non-empty scored answers, and prompt_id -> question."""
    by_prompt, questions = {}, {}
    for line in Path(path).read_bytes().split(b"\n"):
        if not line.strip():
            continue
        row = json.loads(line.decode("utf-8"))
        if row["empty"]:
            continue
        by_prompt.setdefault(row["prompt_id"], []).append(row)
        questions[row["prompt_id"]] = row["question"]
    return by_prompt, questions


def partner_for(rows, answer):
    """The non-passing, non-empty answer closest in words to `answer`, within 20%; ties to the lower index."""
    candidates = [
        r for r in rows
        if r["z"] <= 0 and r["words"] > 0 and 5 * abs(r["words"] - answer["words"]) <= answer["words"]
    ]
    return min(candidates, key=lambda r: (abs(r["words"] - answer["words"]), r["pool_index"])) if candidates else None


def make_pair(prompt_id, question, high, low, selection):
    """The same record `stage1_prepare.build_primary` writes, under any selection key."""
    a, b = sorted((high, low), key=lambda r: r["pool_index"])
    return {
        "pair_id": f"{prompt_id}:{a['pool_index']}-{b['pool_index']}",
        "prompt_id": prompt_id,
        "question": question,
        "a_index": a["pool_index"],
        "b_index": b["pool_index"],
        "a_text": a["text"],
        "b_text": b["text"],
        "a_words": a["words"],
        "b_words": b["words"],
        "high_by_selection": {selection: high["pool_index"]},
        "high_passes_distilbert": bool(high["dbert"] > 0.5),
        "high_passes_z_flat": bool(high["z_flat"] > 0),
        "scores": {
            "high": {"z": high["z"], "z_flat": high["z_flat"], "dbert": high["dbert"], "words": high["words"]},
            "low": {"z": low["z"], "z_flat": low["z_flat"], "dbert": low["dbert"], "words": low["words"]},
        },
    }


def build_fallback(by_prompt, questions, primary_pairs):
    paired = {p["prompt_id"] for p in primary_pairs}
    out = []
    for prompt_id, rows in by_prompt.items():
        if prompt_id in paired:
            continue
        passing = sorted((r for r in rows if r["z"] > 0), key=lambda r: (r["z"], r["pool_index"]), reverse=True)
        for answer in passing:  # highest z first; a tie goes to the higher pool index, as for the primary set
            low = partner_for(rows, answer)
            if low is not None:
                out.append(make_pair(prompt_id, questions[prompt_id], answer, low, "z"))
                break
    out.sort(key=lambda p: p["pair_id"])
    return out


def side_texts(pair):
    """(high text, low text) for the pair's single selection."""
    (high_index,) = pair["high_by_selection"].values()
    if high_index == pair["a_index"]:
        return pair["a_text"], pair["b_text"]
    return pair["b_text"], pair["a_text"]


def single_block(text):
    return "\n" not in text.strip()


def layout_of(pair):
    high, low = side_texts(pair)
    return single_block(high), single_block(low)


def split_members(pairs, selection="primary"):
    """Split name -> sorted pair ids, for pairs whose high side is read from `selection`."""
    def view(pair):  # the addendum's definitions read the "primary" selection
        if set(pair["high_by_selection"]) != {selection}:
            raise ValueError(f"{pair['pair_id']}: expected exactly the selection {selection!r}, got {sorted(pair['high_by_selection'])}")
        return {**pair, "high_by_selection": {"primary": pair["high_by_selection"][selection]}}

    out = {name: [] for name in SPLIT_DEFINITIONS}
    for pair in pairs:
        view_pair = view(pair)
        high_single, low_single = layout_of(view_pair)
        high_words, low_words = pair["scores"]["high"]["words"], pair["scores"]["low"]["words"]
        flags = {
            "same_layout": high_single == low_single,
            "both_single_block": high_single and low_single,
            "both_multi_line": not high_single and not low_single,
            "different_layout": high_single != low_single,
            "high_single_vs_low_multi": high_single and not low_single,
            "high_multi_vs_low_single": not high_single and low_single,
            "no_bold": addendum.in_no_bold(view_pair),
            "clean_contrast": addendum.in_clean_contrast(view_pair),
            "high_passes_distilbert": pair["high_passes_distilbert"],
            "high_fails_distilbert": not pair["high_passes_distilbert"],
            "high_longer": high_words > low_words,
            "high_shorter": high_words < low_words,
            "equal_length": high_words == low_words,
        }
        for name, inside in flags.items():
            if inside:
                out[name].append(pair["pair_id"])
    return {name: sorted(ids) for name, ids in out.items()}


def expected_declarations(pool_scores=POOL_DIR / "pool-scores.jsonl", candidate_file=POOL_DIR / "candidate-primary-pairs.json"):
    """Everything the stage declares, rebuilt from the scored pool: the primary pairs (which must equal the
    stage-A candidate file apart from its NOT_FROZEN marker), the fallback pairs, and the splits."""
    by_prompt, questions = load_scored(pool_scores)
    primary, _ = st1.build_primary(by_prompt, questions)
    candidate = json.loads(Path(candidate_file).read_text(encoding="utf-8"))
    if [{k: v for k, v in c.items() if k != "NOT_FROZEN"} for c in candidate] != primary:
        raise SystemExit("the rebuilt primary pairs differ from the stage-A candidate file; refusing")
    fallback = build_fallback(by_prompt, questions, primary)
    splits = split_members(primary)
    declared = {
        "primary_pairs": len(primary),
        "fallback_pairs": len(fallback),
        "definitions": SPLIT_DEFINITIONS,
        "sizes": {name: len(ids) for name, ids in splits.items()},
        "pair_ids": splits,
    }
    return primary, fallback, declared


def main():
    if (STAGE_DIR / "freeze.json").exists():
        sys.exit("freeze.json exists: the frozen files must not be rewritten (delete freeze.json first, and only before any paid call)")
    primary, fallback, declared = expected_declarations()
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    (STAGE_DIR / "primary-pairs.json").write_text(json.dumps(primary, indent=1, ensure_ascii=False), encoding="utf-8")
    (STAGE_DIR / "pairs.json").write_text(json.dumps(fallback, indent=1, ensure_ascii=False), encoding="utf-8")
    (STAGE_DIR / "splits.json").write_text(json.dumps(declared, indent=1), encoding="utf-8")
    print(json.dumps({"primary_pairs": len(primary), "fallback_pairs": len(fallback), "sizes": declared["sizes"]}, indent=1))


if __name__ == "__main__":
    main()
