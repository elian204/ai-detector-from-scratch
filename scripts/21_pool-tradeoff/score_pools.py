#!/usr/bin/env python3
"""Score the frozen 200-word base pools and freeze the pairs for check 1.

No API call and no training. The pools are the 8 base answers per prompt that
the length-matched L runs drew from the frozen `Qwen/Qwen3-0.6B-Base`
(`results/grpo-length-200/{train,eval}-pool.jsonl`; `base-pool.jsonl` is the
20-prompt dry-run subset and adds nothing).

Three scores are computed for every pool answer:

  z       raw human-class logit (index 0) of the frozen `qwen3-variable`
          detector, before the saved temperature, on the unchanged text
  z_flat  the same logit on the text with all whitespace flattened to single
          spaces (`" ".join(text.split())`), and nothing else changed
  dbert   held-out DistilBERT P(human)

Before any pool answer is scored, the scorer is checked against the values the
L runs stored for their matched base answers (`base_z`, `base_distilbert` in
`eval-step-*.jsonl`). The stored z values are bf16 and a rescore differs from
them by up to about 0.12, so the check accepts that noise and rejects a wrong
logit.

For each selection score, each prompt contributes the pair (highest, lowest) of
its 8 answers, provided the longer of the two has at most 1.2 times the words of
the shorter. Ties for an extreme go to the highest pool index for the top and
the lowest pool index for the bottom, and the number of retained pairs affected
by a tie or by a near-tie is reported. A physical pair chosen by two selections
is stored once, with the high side recorded per selection, so it is judged once.
The pair list is hashed so it is fixed before any judge sees it.
"""

import argparse
import hashlib
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR / "src"))

RESULTS = PROJECT_DIR / "results"
POOL_DIR = RESULTS / "grpo-length-200"
OUT_DIR = RESULTS / "grpo-pool-tradeoff"
CHECK_FILES = (
    RESULTS / "grpo-length-200-floor-w03" / "eval-step-0020.jsonl",
    RESULTS / "grpo-length-200-rank-t1" / "eval-step-0040.jsonl",
    RESULTS / "grpo-length-200-t1" / "eval-step-0040.jsonl",
)
MAX_RATIO = 1.2  # longer answer at most 1.2x the shorter one
Z_DEFINITION = "logit[0]"  # documented: raw human-class logit, index 0
# The stored z values are bf16 numbers. A rescore on GPU or CPU differs from
# them by up to ~0.12 (observed, 150 answers) because bf16 accumulation depends
# on kernel and batching. A wrong logit differs by more than 6. These bounds
# accept the first and reject the second.
Z_MAX_ERROR = 0.25
Z_MEAN_ERROR = 0.05
Z_WRONG_DEFINITION_FACTOR = 50  # runner-up definition must be this much worse
EXTREME_MARGIN = 0.25  # an extreme this close to its neighbour could flip a rescore
SELECTIONS = {"z": "z", "distilbert": "dbert", "z_flat": "z_flat"}


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def flatten_whitespace(text):
    return " ".join(text.split())


def load_pools():
    """prompt_id -> list of 8 pool rows ordered by pool_index."""
    pools = {}
    for name in ("train-pool.jsonl", "eval-pool.jsonl"):
        for row in read_jsonl(POOL_DIR / name):
            pools.setdefault(row["prompt_id"], {})[row["pool_index"]] = row
    result = {}
    for prompt_id, by_index in sorted(pools.items()):
        if sorted(by_index) != list(range(8)):
            raise ValueError(f"{prompt_id}: pool indexes {sorted(by_index)}")
        result[prompt_id] = [by_index[i] for i in range(8)]
    return result


def check_base_pool_is_a_subset(pools):
    """base-pool.jsonl is the 20-prompt dry-run pool; confirm it adds nothing."""
    extra = 0
    for row in read_jsonl(POOL_DIR / "base-pool.jsonl"):
        other = pools.get(row["prompt_id"], [None] * 8)[row["pool_index"]]
        if other is None or other["text"] != row["text"]:
            extra += 1
    return extra


class Scorers:
    def __init__(self, device):
        import torch
        from ai_detector import load_classifier

        self.torch = torch
        self.qwen = load_classifier("qwen3-variable", device=device)
        self.dbert = load_classifier("distilbert", device=device)

    def logits(self, text):
        torch = self.torch
        batch = {
            key: value.to(self.qwen.device)
            for key, value in self.qwen._prepare_batch([text]).items()
        }
        with torch.inference_mode():
            return self.qwen.model(**batch).logits[0].float().cpu().tolist()

    def p_human_dbert(self, text):
        return 1.0 - self.dbert.score_many([text], batch_size=1)[0]


CANDIDATE_Z = {
    "logit[0]": lambda v: v[0],
    "logit[0]-logit[1]": lambda v: v[0] - v[1],
    "logit[1]": lambda v: v[1],
}


def validate(scorers, pools):
    rows = []
    for path in CHECK_FILES:
        for row in read_jsonl(path):
            pool_row = pools[row["prompt_id"]][row["match_pool_index"]]
            if pool_row["text"] != row["base_text"]:
                raise ValueError(
                    f"{path.name} {row['prompt_id']}: matched base is not pool "
                    f"answer {row['match_pool_index']}"
                )
            rows.append(row)
    errors = {name: [] for name in CANDIDATE_Z}
    for row in rows:
        values = scorers.logits(row["base_text"])
        for name, fn in CANDIDATE_Z.items():
            errors[name].append(abs(fn(values) - row["base_z"]))
    summary = {
        name: {"max": max(errs), "mean": sum(errs) / len(errs)}
        for name, errs in errors.items()
    }
    best = min(summary, key=lambda name: summary[name]["mean"])
    d_err = max(
        abs(scorers.p_human_dbert(r["base_text"]) - r["base_distilbert"])
        for r in rows
    )
    runner_up_mean = min(s["mean"] for n, s in summary.items() if n != Z_DEFINITION)
    report = {
        "answers_checked": len(rows),
        "z_definition": Z_DEFINITION,
        "best_fitting_candidate": best,
        "z_candidates": summary,
        "max_abs_z_error": summary[Z_DEFINITION]["max"],
        "mean_abs_z_error": summary[Z_DEFINITION]["mean"],
        "max_abs_distilbert_error": d_err,
        "bounds": {
            "max_z_error": Z_MAX_ERROR,
            "mean_z_error": Z_MEAN_ERROR,
            "runner_up_definition_factor": Z_WRONG_DEFINITION_FACTOR,
        },
    }
    ok = (
        best == Z_DEFINITION
        and summary[Z_DEFINITION]["max"] <= Z_MAX_ERROR
        and summary[Z_DEFINITION]["mean"] <= Z_MEAN_ERROR
        and runner_up_mean >= Z_WRONG_DEFINITION_FACTOR * summary[Z_DEFINITION]["mean"]
        and d_err <= 1e-3
    )
    if not ok:
        raise SystemExit(
            "Scorer does not match the stored values closely enough; stopping.\n"
            + json.dumps(report, indent=2)
        )
    return CANDIDATE_Z[Z_DEFINITION], report


def pair_for(rows, key):
    """((high, low), None, flags) or (None, reason, {}).

    Sort by (score, pool_index): a tie for the top goes to the highest pool
    index and a tie for the bottom to the lowest.
    """
    ordered = sorted(rows, key=lambda r: (r[key], r["pool_index"]))
    low, high = ordered[0], ordered[-1]
    if high[key] == low[key]:
        return None, "all equal", {}
    longer = max(high["words"], low["words"])
    shorter = min(high["words"], low["words"])
    if shorter == 0 or longer / shorter > MAX_RATIO:
        return None, "length", {}
    flags = {
        "tied_extreme": ordered[-1][key] == ordered[-2][key]
        or ordered[0][key] == ordered[1][key],
        "within_margin": key in ("z", "z_flat")
        and (
            ordered[-1][key] - ordered[-2][key] < EXTREME_MARGIN
            or ordered[1][key] - ordered[0][key] < EXTREME_MARGIN
        ),
    }
    return (high, low), None, flags


def freeze_pairs(scored_by_prompt, questions):
    """Canonical pairs (lower pool index = side a), each judged once."""
    pairs = {}
    summary = {}
    for selection, key in SELECTIONS.items():
        used = skipped_length = skipped_equal = tied = near = 0
        for prompt_id, rows in scored_by_prompt.items():
            result, reason, flags = pair_for(rows, key)
            if result is None:
                if reason == "length":
                    skipped_length += 1
                else:
                    skipped_equal += 1
                continue
            high, low = result
            a, b = sorted((high, low), key=lambda r: r["pool_index"])
            pid = f"{prompt_id}:{a['pool_index']}-{b['pool_index']}"
            entry = pairs.setdefault(
                pid,
                {
                    "pair_id": pid,
                    "prompt_id": prompt_id,
                    "question": questions[prompt_id],
                    "a_index": a["pool_index"],
                    "b_index": b["pool_index"],
                    "a_text": a["text"],
                    "b_text": b["text"],
                    "a_words": a["words"],
                    "b_words": b["words"],
                    "high_by_selection": {},
                },
            )
            entry["high_by_selection"][selection] = high["pool_index"]
            used += 1
            tied += flags["tied_extreme"]
            near += flags["within_margin"]
        summary[selection] = {
            "prompts": len(scored_by_prompt),
            "pairs": used,
            "skipped_length_gt_1.2": skipped_length,
            "skipped_all_equal": skipped_equal,
            "retained_with_tied_extreme": tied,
            "retained_with_extreme_within_margin": near,
        }
    summary["margin_for_z_and_z_flat"] = EXTREME_MARGIN
    ordered = [pairs[k] for k in sorted(pairs)]
    return ordered, summary


def alternative_band_counts(scored_by_prompt):
    """No judge involved: how many prompts have ANY in-band pair, and how it
    compares with the extremes. Reported only; not frozen or judged."""
    out = {}
    for selection, key in SELECTIONS.items():
        in_band_prompts = 0
        gaps_extreme = []
        gaps_widest_in_band = []
        for rows in scored_by_prompt.values():
            best = None
            for i, first in enumerate(rows):
                for second in rows[i + 1 :]:
                    longer = max(first["words"], second["words"])
                    shorter = min(first["words"], second["words"])
                    if shorter == 0 or longer / shorter > MAX_RATIO:
                        continue
                    gap = abs(first[key] - second[key])
                    if best is None or gap > best:
                        best = gap
            if best is not None:
                in_band_prompts += 1
                gaps_widest_in_band.append(best)
            values = [r[key] for r in rows]
            gaps_extreme.append(max(values) - min(values))
        out[selection] = {
            "prompts_with_any_in_band_pair": in_band_prompts,
            "mean_gap_between_extremes_all_prompts": round(sum(gaps_extreme) / len(gaps_extreme), 3),
            "mean_gap_widest_in_band_pair": round(sum(gaps_widest_in_band) / len(gaps_widest_in_band), 3)
            if gaps_widest_in_band
            else None,
        }
    return out


def length_vs_score(scored_by_prompt):
    """Why the extremes are so often more than 20% apart in length."""
    out = {}
    for selection, key in SELECTIONS.items():
        ratios = []
        longer_is_high = 0
        for rows in scored_by_prompt.values():
            ordered = sorted(rows, key=lambda r: (r[key], r["pool_index"]))
            low, high = ordered[0], ordered[-1]
            if min(low["words"], high["words"]) == 0:
                continue
            ratios.append(max(low["words"], high["words"]) / min(low["words"], high["words"]))
            longer_is_high += high["words"] > low["words"]
        out[selection] = {
            "median_length_ratio_between_extremes": round(statistics.median(ratios), 3),
            "high_answer_is_the_longer_one": longer_is_high,
            "prompts": len(ratios),
        }
    return out


def spearman_with_words(scored_by_prompt, key):
    """Mean within-prompt Spearman correlation of score with word count."""
    def ranks(values):
        order = sorted(range(len(values)), key=lambda i: values[i])
        out = [0.0] * len(values)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
                j += 1
            for k in range(i, j + 1):
                out[order[k]] = (i + j) / 2
            i = j + 1
        return out

    correlations = []
    for rows in scored_by_prompt.values():
        a = ranks([r[key] for r in rows])
        b = ranks([r["words"] for r in rows])
        ma, mb = sum(a) / len(a), sum(b) / len(b)
        num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
        den = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
        if den:
            correlations.append(num / den)
    return round(sum(correlations) / len(correlations), 3), len(correlations)


def count_positive(scored_by_prompt, key, threshold):
    per_prompt = [sum(1 for r in rows if r[key] > threshold) for rows in scored_by_prompt.values()]
    counts = Counter(per_prompt)
    n = sum(len(rows) for rows in scored_by_prompt.values())
    return {
        "histogram_prompts_by_count": {str(k): counts.get(k, 0) for k in range(9)},
        "answers_over_threshold": sum(per_prompt),
        "answers": n,
        "mean_per_prompt": round(sum(per_prompt) / len(per_prompt), 3),
        "prompts_with_none": counts.get(0, 0),
    }


def scored_from_disk(pools):
    """Rebuild the scored rows from pool-scores.json plus the pool texts."""
    scores = json.loads((OUT_DIR / "pool-scores.json").read_text(encoding="utf-8"))
    expected = {(pid, i) for pid, rows in pools.items() for i in range(len(rows))}
    seen = {(row["prompt_id"], row["pool_index"]) for row in scores}
    if seen != expected or len(scores) != len(expected):
        raise SystemExit(
            "pool-scores.json does not cover exactly the current pool answers "
            f"({len(seen)} scored, {len(expected)} expected); rescore instead of --freeze-only"
        )
    by_prompt = {}
    for row in scores:
        pool_row = pools[row["prompt_id"]][row["pool_index"]]
        if pool_row["words"] != row["words"]:
            raise SystemExit(
                f"{row['prompt_id']}[{row['pool_index']}]: word count changed since scoring; "
                "rescore instead of --freeze-only"
            )
        by_prompt.setdefault(row["prompt_id"], []).append({**row, "text": pool_row["text"]})
    for rows in by_prompt.values():
        rows.sort(key=lambda r: r["pool_index"])
    return by_prompt


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument(
        "--freeze-only",
        action="store_true",
        help="reuse pool-scores.json and summary.json; rebuild pairs and statistics only",
    )
    args = parser.parse_args()

    pools = load_pools()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    old_summary = {}
    if args.freeze_only:
        old_summary = json.loads((OUT_DIR / "summary.json").read_text(encoding="utf-8"))
        scored_by_prompt = scored_from_disk(pools)
        validation = old_summary["validation"]
        extra = old_summary["base_pool_rows_missing_from_train_eval"]
    else:
        extra = check_base_pool_is_a_subset(pools)
        scorers = Scorers(args.device)
        z_fn, validation = validate(scorers, pools)
        print("scorer matches stored values:", json.dumps(validation), flush=True)
        scored_by_prompt = {}
        for number, (prompt_id, rows) in enumerate(pools.items(), start=1):
            scored_by_prompt[prompt_id] = [
                {
                    "prompt_id": prompt_id,
                    "pool_index": row["pool_index"],
                    "words": row["words"],
                    "text": row["text"],
                    "z": z_fn(scorers.logits(row["text"])),
                    "z_flat": z_fn(scorers.logits(flatten_whitespace(row["text"]))),
                    "dbert": scorers.p_human_dbert(row["text"]),
                }
                for row in rows
            ]
            if number % 20 == 0:
                print(f"scored {number}/{len(pools)} prompts", flush=True)
        scores = [
            {k: v for k, v in r.items() if k != "text"}
            for rows in scored_by_prompt.values()
            for r in rows
        ]
        (OUT_DIR / "pool-scores.json").write_text(json.dumps(scores, indent=1), encoding="utf-8")

    questions = {pid: rows[0]["question"] for pid, rows in pools.items()}
    pairs, pair_summary = freeze_pairs(scored_by_prompt, questions)
    pairs_blob = json.dumps(pairs, indent=1, ensure_ascii=False)
    (OUT_DIR / "pairs.json").write_text(pairs_blob, encoding="utf-8")
    digest = hashlib.sha256(pairs_blob.encode("utf-8")).hexdigest()

    summary = {
        "pools": "results/grpo-length-200/{train,eval}-pool.jsonl",
        "base_pool_rows_missing_from_train_eval": extra,
        "validation": validation,
        "max_length_ratio": MAX_RATIO,
        "tie_break": "top tie -> highest pool index; bottom tie -> lowest pool index",
        "pair_selection": pair_summary,
        "canonical_pairs_to_judge": len(pairs),
        "alternative_band_search_not_judged": alternative_band_counts(scored_by_prompt),
        "length_of_extremes": length_vs_score(scored_by_prompt),
        "mean_within_prompt_spearman_score_vs_words": {
            selection: dict(zip(("rho", "prompts"), spearman_with_words(scored_by_prompt, key)))
            for selection, key in SELECTIONS.items()
        },
        "sigmoid_z_over_half": count_positive(scored_by_prompt, "z", 0.0),
        "sigmoid_z_flat_over_half": count_positive(scored_by_prompt, "z_flat", 0.0),
        "distilbert_over_half": count_positive(scored_by_prompt, "dbert", 0.5),
        "pairs_sha256": digest,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in (
        "pair_selection", "canonical_pairs_to_judge", "alternative_band_search_not_judged",
        "length_of_extremes", "mean_within_prompt_spearman_score_vs_words", "pairs_sha256")}, indent=1))


if __name__ == "__main__":
    main()
