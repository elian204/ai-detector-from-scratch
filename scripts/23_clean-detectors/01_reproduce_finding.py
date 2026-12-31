#!/usr/bin/env python3
"""Reproduce the ends finding: (0) the dataset rule, (a) cut the ends, (b) mid-sentence endings.

No training, no API. (a) uses the two existing detectors on unchanged text, original spacing kept,
so only the ends differ between the versions of one text.
"""

import json
import random
import statistics
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT / "src"), str(PROJECT / "scripts" / "21_pool-tradeoff"), str(Path(__file__).parent)]

from textops import (cut_both_ends, drop_first_and_last_sentence, ends_mid_sentence,
                     lacks_final_punctuation, starts_lowercase)

RESULTS = PROJECT / "results"
OUT = RESULTS / "clean-detectors"
SEED = 20261230
N = 50
MIN_WORDS, MAX_WORDS = 80, 400
MAX_DBERT_TOKENS = 512  # every version must fit, or a cut at the end would be invisible to DistilBERT


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_bytes().split(b"\n") if line.strip()]


def dataset_rule(ds):
    out = {}
    for split in ("train", "validation", "test"):
        flagged = {0: 0, 1: 0}
        total = {0: 0, 1: 0}
        for text, label in zip(ds[split]["text"], ds[split]["label"]):
            total[label] += 1
            flagged[label] += starts_lowercase(text) or lacks_final_punctuation(text)
        out[split] = {
            "human_clean_both_ends": 1 - flagged[0] / total[0],
            "ai_clean_both_ends": 1 - flagged[1] / total[1],
            "rule_accuracy": (flagged[0] + total[1] - flagged[1]) / (total[0] + total[1]),
        }
    return out


def eligible(text, tokenizer):
    n = len(text.split())
    if not MIN_WORDS <= n <= MAX_WORDS:
        return None
    cut, control = cut_both_ends(text), drop_first_and_last_sentence(text)
    if cut is None or control is None or len(control.split()) < 20:
        return None
    if len(tokenizer(text)["input_ids"]) > MAX_DBERT_TOKENS:
        return None
    return {"original": text, "ends_cut": cut, "sentences_dropped": control}


def pick(candidates, rng, tokenizer):
    rng.shuffle(candidates)
    rows = []
    for key, text in candidates:
        versions = eligible(text, tokenizer)
        if versions:
            rows.append({"id": key, "versions": versions})
        if len(rows) == N:
            return rows
    raise SystemExit("not enough eligible texts")


def margin(logits):
    """Human minus AI logit. Its sign is the verdict the deployed detector gives (softmax at 0.5).

    The earlier notes call an answer passing when logit[0] alone is above 0, which is close but not
    the same rule, so counts here can differ from theirs by a few answers.
    """
    return logits[0] - logits[1]


def part_a(ds):
    from score_pools import Scorers

    rng = random.Random(SEED)
    test = [(i, t) for i, t, l in zip(ds["test"]["id"], ds["test"]["text"], ds["test"]["label"]) if l == 1]
    pool = {}
    for row in read_jsonl(RESULTS / "grpo-pool-4b" / "pool.jsonl"):
        pool.setdefault(row["prompt_id"], []).append(row)
    four_b = []  # one random answer per prompt
    for pid in sorted(pool):
        row = rng.choice(pool[pid])
        four_b.append((f"{pid}:{row['pool_index']}", row["text"]))
    scorers = Scorers("cuda")
    tok = scorers.dbert.tokenizer
    groups = {"ai_test": pick(test, rng, tok), "pool_4b": pick(four_b, rng, tok)}
    summary = {}
    for name, rows in groups.items():
        for row in rows:
            row["scores"] = {
                v: {"z": margin(scorers.logits(t)), "dbert": scorers.p_human_dbert(t), "words": len(t.split())}
                for v, t in row["versions"].items()
            }
        summary[name] = {}
        for version in ("original", "ends_cut", "sentences_dropped"):
            s = [r["scores"][version] for r in rows]
            o = [r["scores"]["original"] for r in rows]
            summary[name][version] = {
                "median_words": statistics.median(x["words"] for x in s),
                "qwen_human": sum(x["z"] > 0 for x in s),
                "qwen_mean_margin": round(statistics.mean(x["z"] for x in s), 2),
                "qwen_flips": sum((x["z"] > 0) != (y["z"] > 0) for x, y in zip(s, o)),
                "dbert_human": sum(x["dbert"] > 0.5 for x in s),
                "dbert_mean_p": round(statistics.mean(x["dbert"] for x in s), 3),
                "dbert_flips": sum((x["dbert"] > 0.5) != (y["dbert"] > 0.5) for x, y in zip(s, o)),
                "both_human": sum(x["z"] > 0 and x["dbert"] > 0.5 for x in s),
            }
    return groups, summary


def part_b():
    checks = {
        "T1": ("grpo-length-200-t1", ("0020", "0040")),
        "rank": ("grpo-length-200-rank-t1", ("0020", "0040")),
        "std_floor_w0.1": ("grpo-length-200-floor-w01", ("0020",)),
        "std_floor_w0.3": ("grpo-length-200-floor-w03", ("0020",)),
    }
    out = {}
    for name, (folder, steps) in checks.items():
        for step in steps:
            rows = read_jsonl(RESULTS / folder / f"eval-step-{step}.jsonl")
            trained = [ends_mid_sentence(r["text"]) for r in rows]
            base = [ends_mid_sentence(r["base_text"]) for r in rows]
            clean = [r for r, t in zip(rows, trained) if not t]
            cut = [r for r, t in zip(rows, trained) if t]
            passing = lambda rs: sum(r["z"] > 0 and r["distilbert"] > 0.5 for r in rs)  # stored z is logit[0]
            out[f"{name}@{int(step)}"] = {
                "n": len(rows),
                "trained_mid": sum(trained), "base_mid": sum(base),
                "trained_only": sum(t and not b for t, b in zip(trained, base)),
                "base_only": sum(b and not t for t, b in zip(trained, base)),
                "trained_hit_700_cap": sum(r["gen_tokens"] >= 700 for r in rows),
                "trained_mid_not_at_cap": sum(t and r["gen_tokens"] < 700 for t, r in zip(trained, rows)),
                "trained_empty": sum(not r["text"].strip() for r in rows),
                "trained_starts_lowercase": sum(starts_lowercase(r["text"]) for r in rows),
                "base_starts_lowercase": sum(starts_lowercase(r["base_text"]) for r in rows),
                "trained_pass_both_if_mid": [passing(cut), len(cut)],
                "trained_pass_both_if_clean": [passing(clean), len(clean)],
                "examples_of_mid_endings": [r["text"][-90:] for r in cut[:6]],
            }
    return out


def main():
    from datasets import load_dataset

    ds = load_dataset("rasbt/human-vs-ai-50k")
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"rule": dataset_rule(ds), "part_b": part_b()}
    groups, report["part_a"] = part_a(ds)
    (OUT / "finding-cut-texts.json").write_text(json.dumps(groups, indent=1, ensure_ascii=False))
    (OUT / "finding.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
