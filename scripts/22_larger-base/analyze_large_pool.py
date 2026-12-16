#!/usr/bin/env python3
"""Stage A for a larger base model: merge, score, and apply the frozen primary rule.

No judge, no training, nothing frozen. Steps (each can be run alone):

  merge    Join the shard files into `pool.jsonl`, in the stored pools' prompt order,
           and check that it is complete: 180 prompts x 8 answers, the same prompt ids
           and questions as the existing pools.
  score    Score every non-empty answer exactly as the 0.6B pool was scored: raw z
           (the human-class logit, index 0, before temperature), z on whitespace-
           flattened text, and DistilBERT P(human), batch size 1, bf16.
  report   Pass rates, word counts of passing against failing answers, and the primary
           pairs the SAME frozen rule gives (`stage1_prepare.primary_pair`, unchanged),
           side by side with the 0.6B pool. Writes `stage-a-summary.json`,
           `candidate-primary-pairs.json` (not frozen) and prints a comparison.

Empty answers (0 words) are reported and left unscored. They are not eligible as either
side of a pair: the frozen rule never met one, and scoring a placeholder could make an
empty string a prompt's "highest" answer and hide real passing ones.
"""

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR / "scripts" / "21_pool-tradeoff"))
import importlib.util  # noqa: E402
import score_pools as sp  # noqa: E402
import stage1_prepare as st1  # noqa: E402

_spec = importlib.util.spec_from_file_location("sample_pool", Path(__file__).resolve().parent / "sample_pool.py")
sampler = importlib.util.module_from_spec(_spec)
sys.modules["sample_pool"] = sampler
_spec.loader.exec_module(sampler)  # the sampler's own seed rule and JSONL reader, not copies of them

OUT_DIR = PROJECT_DIR / "results" / "grpo-pool-4b"
OLD = PROJECT_DIR / "results" / "grpo-pool-tradeoff"
EXPECTED_ANSWERS_PER_PROMPT = 8
EXPECTED_MODEL = "Qwen/Qwen3-4B-Base"
# The settings of the existing 0.6B pools; every row of the larger pool must carry them.
EXPECTED_SETTINGS = {"seed": 42, "temperature": 0.8, "top_p": 0.9, "max_new_tokens": 700, "prompt_words": 200}


def read_jsonl(path):
    return sampler.read_jsonl(path)


def write_jsonl(path, rows):
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def stored_order():
    """prompt_id -> question, in the stored pools' order (eval pool first)."""
    order = {}
    for name in ("eval-pool.jsonl", "train-pool.jsonl"):
        for row in read_jsonl(sp.POOL_DIR / name):
            order.setdefault(row["prompt_id"], row["question"])
    return order


def merge(shard_files, out_path, expected_model=EXPECTED_MODEL):
    order = stored_order()
    by_prompt = {}
    problems = []
    for path in shard_files:
        for row in read_jsonl(path):
            slot = by_prompt.setdefault(row["prompt_id"], {})
            if row["pool_index"] in slot:
                problems.append(f"{row['prompt_id']}[{row['pool_index']}] appears more than once")
            slot[row["pool_index"]] = row
            for key, value in EXPECTED_SETTINGS.items():
                if row.get(key) != value:
                    problems.append(f"{row['prompt_id']}[{row['pool_index']}]: {key} is {row.get(key)!r}, expected {value!r}")
            if row.get("model") != expected_model:
                problems.append(f"{row['prompt_id']}[{row['pool_index']}]: model is {row.get('model')!r}, expected {expected_model!r}")
            if row.get("prompt_seed") != sampler.prompt_seed(row.get("seed"), row["prompt_id"]):
                problems.append(f"{row['prompt_id']}[{row['pool_index']}]: prompt_seed is not the per-prompt seed (a sequential or foreign sample?)")
    if set(by_prompt) != set(order):
        problems.append(f"prompts differ: {len(set(order) - set(by_prompt))} missing, {len(set(by_prompt) - set(order))} unexpected")
    merged = []
    for prompt_id, question in order.items():
        answers = by_prompt.get(prompt_id, {})
        if sorted(answers) != list(range(EXPECTED_ANSWERS_PER_PROMPT)):
            problems.append(f"{prompt_id}: pool indexes {sorted(answers)}")
            continue
        for index in range(EXPECTED_ANSWERS_PER_PROMPT):
            row = answers[index]
            if row["question"] != question:
                problems.append(f"{prompt_id}: question differs from the stored pool")
            if row["words"] != len(row["text"].split()):
                problems.append(f"{prompt_id}[{index}]: words does not match the text")
            merged.append(row)
    if problems:
        raise SystemExit("pool is not complete or consistent:\n  " + "\n  ".join(problems[:20]))
    write_jsonl(out_path, merged)
    return merged


def score(pool_path, out_path, device):
    scorers = sp.Scorers(device)
    # The same check the 0.6B pool passed: the scorer must reproduce the stored values.
    z_of, validation = sp.validate(scorers, sp.load_pools())
    (OUT_DIR / "scorer-validation.json").write_text(json.dumps(validation, indent=1), encoding="utf-8")
    print("scorer matches the stored values:", json.dumps({k: validation[k] for k in ("max_abs_z_error", "mean_abs_z_error", "max_abs_distilbert_error")}), flush=True)
    rows = read_jsonl(pool_path)
    scored = []
    for number, row in enumerate(rows, start=1):
        row = dict(row)
        if row["words"] == 0:
            row.update(z=None, z_flat=None, dbert=None, empty=True)
        else:
            row.update(
                z=z_of(scorers.logits(row["text"])),
                z_flat=z_of(scorers.logits(sp.flatten_whitespace(row["text"]))),
                dbert=scorers.p_human_dbert(row["text"]),
                empty=False,
            )
        scored.append(row)
        if number % 100 == 0:
            print(f"scored {number}/{len(rows)}", flush=True)
    write_jsonl(out_path, scored)
    return scored


def by_prompt_non_empty(rows):
    out = {}
    for row in rows:
        if not row["empty"]:
            out.setdefault(row["prompt_id"], []).append(row)
    return out


def pool_shape(rows):
    """How the answers are distributed in length, and how often they stop or are cut off."""
    words = [r["words"] for r in rows if r["words"] > 0]
    if not words:
        raise SystemExit("every answer in the pool is empty; there is nothing to report")
    return {
        "answers": len(rows),
        "empty_answers": sum(1 for r in rows if r["words"] == 0),
        "hit_700_token_cap": sum(1 for r in rows if r.get("hit_cap")),
        "words": st1.quartiles(words),
        "mean_words": round(statistics.mean(words), 1),
        "within_20pct_of_200_words": sum(1 for w in words if 160 <= w <= 240),
        "share_within_20pct_of_200_words": round(sum(1 for w in words if 160 <= w <= 240) / len(words), 4),
    }


def old_pool_shape():
    rows = []
    for name in ("eval-pool.jsonl", "train-pool.jsonl"):
        rows += read_jsonl(sp.POOL_DIR / name)
    for row in rows:
        row["hit_cap"] = row["gen_tokens"] >= 700
    return pool_shape(rows)


def pass_counts_with_both_denominators(rows, by_prompt):
    """pass_counts over the scored answers, plus the share of ALL generated answers.

    Empty answers are left unscored, so the two shares differ when there are any.
    The 0.6B pool has none, so its two shares are equal.
    """
    counts = st1.pass_counts(by_prompt)
    generated = len(rows)
    all_prompts = len({r["prompt_id"] for r in rows})
    for entry in counts.values():
        entry["answers_generated"] = generated
        entry["share_of_generated"] = round(entry["answers_passing"] / generated, 4)
        entry["prompts_in_pool"] = all_prompts  # a prompt whose answers were all empty is still a prompt
    return counts


def skip_diagnosis(by_prompt):
    """Why prompts with a passing answer end up without a primary pair.

    For each prompt whose highest-z answer passes, is there a non-passing, non-empty
    answer within 20% of the high answer's word count (the frozen band)? Compares the
    high answer's length, in words and relative to its own prompt's median, for the
    prompts that get a pair and those that do not.
    """
    paired, skipped = [], []
    for rows in by_prompt.values():
        high = max(rows, key=lambda r: (r["z"], r["pool_index"]))
        if not high["z"] > 0:
            continue
        partners = [
            r for r in rows
            if r["z"] <= 0 and r["words"] > 0 and 5 * abs(r["words"] - high["words"]) <= high["words"]
        ]
        median_words = statistics.median(r["words"] for r in rows)
        (paired if partners else skipped).append((high["words"], high["words"] / median_words))

    def describe(group):
        if not group:
            return {"prompts": 0}
        return {
            "prompts": len(group),
            "high_answer_median_words": statistics.median(w for w, _ in group),
            "high_answer_median_ratio_to_its_prompts_median": round(statistics.median(r for _, r in group), 2),
        }

    high_words = [w for w, _ in paired + skipped]
    return {
        "prompts_with_a_passing_highest_answer": len(high_words),
        "paired": describe(paired),
        "skipped_no_partner_within_20pct": describe(skipped),
        "share_of_highest_z_answers_outside_160_240_words": round(sum(1 for w in high_words if not 160 <= w <= 240) / len(high_words), 2)
        if high_words else None,
    }


def report(scored_path):
    rows = read_jsonl(scored_path)
    by_prompt = by_prompt_non_empty(rows)
    if not by_prompt:
        raise SystemExit("every answer in the pool is empty; there is nothing to report")
    questions = {pid: rs[0]["question"] for pid, rs in by_prompt.items()}
    pairs, skipped = st1.build_primary(by_prompt, questions)
    all_empty = len({r["prompt_id"] for r in rows} - set(by_prompt))
    if all_empty:
        skipped["every answer empty"] = all_empty
    pair_blob = [{**p, "NOT_FROZEN": "candidate only; frozen after the user's OK"} for p in pairs]
    (OUT_DIR / "candidate-primary-pairs.json").write_text(json.dumps(pair_blob, indent=1, ensure_ascii=False), encoding="utf-8")

    old_summary = json.loads((OLD / "stage1-summary.json").read_text(encoding="utf-8"))
    diffs = [abs(p["scores"]["high"]["words"] - p["scores"]["low"]["words"]) for p in pairs]
    literal_pairs, literal_summary = sp.freeze_pairs(by_prompt, questions)
    summary = {
        "model": rows[0]["model"],
        "pool": pool_shape(rows),
        "pool_0.6b": old_pool_shape(),
        "pass_counts": pass_counts_with_both_denominators(rows, by_prompt),
        "word_counts_passing_vs_failing": st1.word_count_split(by_prompt),
        "primary": {
            "prompts_with_a_passing_answer": sum(1 for rs in by_prompt.values() if any(r["z"] > 0 for r in rs)),
            "pairs": len(pairs),
            "skipped": dict(skipped),
            "high_also_passes_distilbert": sum(p["high_passes_distilbert"] for p in pairs),
            "high_is_longer": sum(p["scores"]["high"]["words"] > p["scores"]["low"]["words"] for p in pairs),
            "high_is_shorter": sum(p["scores"]["high"]["words"] < p["scores"]["low"]["words"] for p in pairs),
            "median_abs_word_difference": statistics.median(diffs) if diffs else None,
        },
        "why_prompts_are_skipped": skip_diagnosis(by_prompt),
        "literal_extremes_for_reference": {k: v for k, v in literal_summary.items() if k != "margin_for_z_and_z_flat"},
        "primary_0.6b_for_comparison": old_summary["primary"],
        "pass_counts_0.6b": old_summary["pass_counts"],
        "word_counts_0.6b": old_summary["word_counts_passing_vs_failing"],
    }
    (OUT_DIR / "stage-a-summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def print_comparison(s):
    print(f"model: {s['model']}")
    for name, key in (("4B pool", "pool"), ("0.6B pool", "pool_0.6b")):
        p = s[key]
        w = p["words"]
        print(f"  {name:10s} answers {p['answers']}, empty {p['empty_answers']}, hit 700-token cap {p['hit_700_token_cap']}, "
              f"words Q1/median/Q3 {w['q1']:.0f}/{w['median']:.0f}/{w['q3']:.0f}, within 160-240 words {100*p['share_within_20pct_of_200_words']:.0f}%")
    print("pass rates, answers (prompts with >=1)    4B                      0.6B")
    for k in s["pass_counts"]:
        a, b = s["pass_counts"][k], s["pass_counts_0.6b"][k]
        print(f"  {k:30s} {a['answers_passing']:4d}/{a['answers']} scored ({100*a['share_of_answers']:.1f}%), "
              f"{100*a['share_of_generated']:.1f}% of {a['answers_generated']} generated [{a['prompts_with_at_least_one']:3d} prompts]   "
              f"{b['answers_passing']:4d}/{b['answers']} ({100*b['share_of_answers']:.1f}%) [{b['prompts_with_at_least_one']:3d}]")
    print("words, passing vs failing  [n, Q1/median/Q3]")
    for k in s["word_counts_passing_vs_failing"]:
        f = lambda d: f"n={d['n']:4d} {d['q1']:.0f}/{d['median']:.0f}/{d['q3']:.0f}" if d["n"] else "n=0"
        a, b = s["word_counts_passing_vs_failing"][k], s["word_counts_0.6b"][k]
        print(f"  {k:30s} 4B pass {f(a['passing'])} fail {f(a['failing'])}   |   0.6B pass {f(b['passing'])} fail {f(b['failing'])}")
    p, o = s["primary"], s["primary_0.6b_for_comparison"]
    print(f"primary pairs, same frozen rule: 4B {p['pairs']} (of {p['prompts_with_a_passing_answer']} prompts with a passing answer) vs 0.6B {o['pairs']} (of {o['prompts_with_a_passing_answer']})")
    d = s["why_prompts_are_skipped"]
    print(f"  prompts skipped for no partner: high answer median words {d['skipped_no_partner_within_20pct']['high_answer_median_words']} "
          f"(ratio to its prompt's median {d['skipped_no_partner_within_20pct']['high_answer_median_ratio_to_its_prompts_median']}) vs "
          f"{d['paired']['high_answer_median_words']} ({d['paired']['high_answer_median_ratio_to_its_prompts_median']}) for paired prompts; "
          f"{100*d['share_of_highest_z_answers_outside_160_240_words']:.0f}% of highest-z answers fall outside 160-240 words")
    print(f"  skipped {p['skipped']} | high also passes DistilBERT {p['high_also_passes_distilbert']} | longer/shorter {p['high_is_longer']}/{p['high_is_shorter']} | median |word diff| {p['median_abs_word_difference']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=("merge", "score", "report"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.step == "merge":
        rows = merge(sorted(OUT_DIR.glob("pool.shard*.jsonl")), OUT_DIR / "pool.jsonl")
        print(f"merged {len(rows)} answers for {len(rows) // EXPECTED_ANSWERS_PER_PROMPT} prompts; model {rows[0]['model']}")
    elif args.step == "score":
        score(OUT_DIR / "pool.jsonl", OUT_DIR / "pool-scores.jsonl", args.device)
    else:
        print_comparison(report(OUT_DIR / "pool-scores.jsonl"))


if __name__ == "__main__":
    main()
