#!/usr/bin/env python3
"""Stage 1 preparation: free pass-count statistics and the primary pair set.

No API call, no model, no training. Reads `pool-scores.json` (scores for the
1,440 base-pool answers) and the pool texts, and writes

  results/grpo-pool-tradeoff/stage1-summary.json
  results/grpo-pool-tradeoff/primary-pairs.json

Passing means: raw z > 0 (sigmoid(z) > 0.5), flattened z > 0, DistilBERT
P(human) > 0.5. "Joint" means both detectors pass.

Primary pair, per prompt with at least one passing answer (by raw z):
  high = the answer with the highest raw z (a tie goes to the higher pool index)
  low  = the answer that does NOT pass (z <= 0) and is closest in word count to
         `high`, provided its word count is within 20% of the high answer's:
         |words(low) - words(high)| <= 0.2 * words(high). The band is anchored
         on the high answer, so the closest non-passing answer is inside it
         exactly when any non-passing answer is. A tie in closeness goes to the
         lower pool index. The prompt is skipped when no such answer exists.

Pair format matches `pairs.json`: side a is the lower pool index, and the high
side is recorded per selection. Extra fields (`high_passes_distilbert` and the
scores) are metadata and are not shown to any judge.
"""

import hashlib
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_pools as sp  # noqa: E402  (reuses the frozen pool loader and band rule)

OUT_DIR = sp.OUT_DIR

SCORERS = {
    "z": lambda r: r["z"] > 0,
    "z_flat": lambda r: r["z_flat"] > 0,
    "distilbert": lambda r: r["dbert"] > 0.5,
    "joint_z_and_distilbert": lambda r: r["z"] > 0 and r["dbert"] > 0.5,
    "joint_z_flat_and_distilbert": lambda r: r["z_flat"] > 0 and r["dbert"] > 0.5,
}


def quartiles(values):
    if not values:
        return {"n": 0, "q1": None, "median": None, "q3": None}
    if len(values) == 1:
        v = float(values[0])
        return {"n": 1, "q1": v, "median": v, "q3": v}
    q1, median, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return {"n": len(values), "q1": q1, "median": median, "q3": q3}


def pass_counts(by_prompt):
    """Answers and prompts passing, for every scorer, with a per-prompt histogram."""
    out = {}
    answers = sum(len(rows) for rows in by_prompt.values())
    for name, test in SCORERS.items():
        per_prompt = [sum(1 for r in rows if test(r)) for rows in by_prompt.values()]
        histogram = Counter(per_prompt)
        out[name] = {
            "answers_passing": sum(per_prompt),
            "answers": answers,
            "share_of_answers": round(sum(per_prompt) / answers, 4),
            "prompts_with_at_least_one": sum(1 for n in per_prompt if n > 0),
            "prompts": len(by_prompt),
            "histogram_prompts_by_count": {str(k): histogram.get(k, 0) for k in range(9)},
        }
    return out


def word_count_split(by_prompt):
    """Word counts of passing vs failing answers, per scorer: n, quartiles."""
    out = {}
    for name, test in SCORERS.items():
        passing, failing = [], []
        for rows in by_prompt.values():
            for r in rows:
                (passing if test(r) else failing).append(r["words"])
        out[name] = {"passing": quartiles(passing), "failing": quartiles(failing)}
    return out


def primary_pair(rows):
    """((high, low), None) or (None, reason). See the module docstring."""
    ordered = sorted(rows, key=lambda r: (r["z"], r["pool_index"]))
    high = ordered[-1]
    if not high["z"] > 0:
        return None, "no passing answer"
    # Integer test of |diff| <= 0.2 * words(high): 5 * |diff| <= words(high).
    candidates = [
        row
        for row in rows
        if row["z"] <= 0
        and row["words"] > 0
        and 5 * abs(row["words"] - high["words"]) <= high["words"]
    ]
    if not candidates:
        return None, "no non-passing answer within 20% of the high answer's word count"
    low = min(candidates, key=lambda r: (abs(r["words"] - high["words"]), r["pool_index"]))
    return (high, low), None


def build_primary(by_prompt, questions):
    pairs = []
    skipped = Counter()
    for prompt_id, rows in by_prompt.items():
        result, reason = primary_pair(rows)
        if result is None:
            skipped[reason] += 1
            continue
        high, low = result
        a, b = sorted((high, low), key=lambda r: r["pool_index"])
        pairs.append(
            {
                "pair_id": f"{prompt_id}:{a['pool_index']}-{b['pool_index']}",
                "prompt_id": prompt_id,
                "question": questions[prompt_id],
                "a_index": a["pool_index"],
                "b_index": b["pool_index"],
                "a_text": a["text"],
                "b_text": b["text"],
                "a_words": a["words"],
                "b_words": b["words"],
                "high_by_selection": {"primary": high["pool_index"]},
                "high_passes_distilbert": bool(high["dbert"] > 0.5),
                "high_passes_z_flat": bool(high["z_flat"] > 0),
                "scores": {
                    "high": {"z": high["z"], "z_flat": high["z_flat"], "dbert": high["dbert"], "words": high["words"]},
                    "low": {"z": low["z"], "z_flat": low["z_flat"], "dbert": low["dbert"], "words": low["words"]},
                },
            }
        )
    pairs.sort(key=lambda p: p["pair_id"])
    return pairs, skipped


def main():
    pools = sp.load_pools()
    by_prompt = sp.scored_from_disk(pools)
    questions = {pid: rows[0]["question"] for pid, rows in pools.items()}

    pairs, skipped = build_primary(by_prompt, questions)
    blob = json.dumps(pairs, indent=1, ensure_ascii=False)
    (OUT_DIR / "primary-pairs.json").write_text(blob, encoding="utf-8")

    secondary = json.loads((OUT_DIR / "pairs.json").read_text(encoding="utf-8"))
    secondary_ids = {p["pair_id"] for p in secondary}
    primary_ids = {p["pair_id"] for p in pairs}
    diffs = [abs(p["scores"]["high"]["words"] - p["scores"]["low"]["words"]) for p in pairs]
    summary = {
        "pass_counts": pass_counts(by_prompt),
        "word_counts_passing_vs_failing": word_count_split(by_prompt),
        "primary": {
            "prompts_with_a_passing_answer": sum(
                1 for rows in by_prompt.values() if any(r["z"] > 0 for r in rows)
            ),
            "pairs": len(pairs),
            "skipped": dict(skipped),
            "high_also_passes_distilbert": sum(p["high_passes_distilbert"] for p in pairs),
            "high_also_passes_z_flat": sum(p["high_passes_z_flat"] for p in pairs),
            "high_is_longer": sum(
                p["scores"]["high"]["words"] > p["scores"]["low"]["words"] for p in pairs
            ),
            "high_is_shorter": sum(
                p["scores"]["high"]["words"] < p["scores"]["low"]["words"] for p in pairs
            ),
            "median_abs_word_difference": statistics.median(diffs) if diffs else None,
            "overlap_with_secondary_103": len(primary_ids & secondary_ids),
            "primary_pairs_sha256": hashlib.sha256(blob.encode("utf-8")).hexdigest(),
        },
    }
    (OUT_DIR / "stage1-summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
