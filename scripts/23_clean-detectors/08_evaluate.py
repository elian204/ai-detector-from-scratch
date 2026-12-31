#!/usr/bin/env python3
"""The checks of results/clean-detectors/PLAN.md, for the old and the clean detectors."""

import argparse
import json
import math
import random
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT / "src"), str(Path(__file__).parent)]

from textops import canonicalise, cut_offsets, drop_first_and_last_sentence, trim_to_whole_sentences

ROOT = Path("/data1/eli-bogdanov/clean_detectors_v1")
OUT = PROJECT / "results/clean-detectors"
SEED, LIMIT, LOW, HIGH = 20261230, 600, 60, 400
VERSIONS = ("original", "ends_cut", "start_cut", "end_cut", "sentences_dropped")
DETECTORS = {
    "old_qwen3": ("qwen3-variable", None), "old_distilbert": ("distilbert", None),
    "clean_qwen3": ("qwen3-variable", ROOT / "models/qwen3-main"), "clean_distilbert": ("distilbert", ROOT / "models/distilbert-main"),
    "clean_roberta_web": ("distilbert", ROOT / "models/roberta-web"),
}


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_bytes().split(b"\n") if line.strip()]


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(mid - half, 4), round(mid + half, 4)]


def versions(text, toks):
    """All versions of one text, or None. The sentence-drop control is optional and may be missing."""
    at = cut_offsets(text)
    if not LOW <= len(text.split()) <= HIGH or not at:
        return None
    if any(len(t(text, verbose=False)["input_ids"]) > 511 for t in toks):  # the cut versions are shorter
        return None
    inner = drop_first_and_last_sentence(text)
    return {"original": text, "ends_cut": text[at[0] : at[1]], "start_cut": text[at[0] :], "end_cut": text[: at[1]],
            "sentences_dropped": inner if inner and len(inner.split()) >= 25 else None}


def build_sets(toks):
    main, web = jsonl(ROOT / "data/main-test.jsonl"), jsonl(ROOT / "data/web-test.jsonl")
    raw = {
        "own_human": [(r["id"], r["clean_text"], r["group"]) for r in main if r["label"] == 0],
        "own_original_ai": [(r["id"], r["clean_text"], r["group"]) for r in main if r["origin"] == "original_ai"],
        "own_base": [(r["id"], r["clean_text"], r["group"]) for r in main if r["origin"].startswith("base")],
        "web_human": [(r["id"], r["clean_text"], r["group"]) for r in web if r["label"] == 0],
        "web_ai": [(r["id"], r["clean_text"], r["group"]) for r in web if r["label"] == 1],
    }
    test_sites = {r["group"] for r in web if r["label"] == 0}
    intact = []
    for p in jsonl(ROOT / "fineweb/pages.jsonl"):
        if p["site"] in test_sites:
            kept, target = [], random.Random(p["id"]).randint(120, 280)
            for para in p["paragraphs"]:
                kept.append(para)
                if sum(len(k.split()) for k in kept) >= target:
                    break
            intact.append((p["id"], canonicalise("\n\n".join(kept)), p["site"]))
    raw["web_human_intact"] = intact
    for name, files in (("pool_4b", ["grpo-pool-4b/pool.jsonl"]), ("pool_0.6b", ["grpo-length-200/eval-pool.jsonl", "grpo-length-200/train-pool.jsonl"])):
        by_prompt = {}
        for f in files:
            for r in jsonl(PROJECT / "results" / f):
                by_prompt.setdefault(r["prompt_id"], []).append(r)
        raw[name] = []
        for pid in sorted(by_prompt):
            options = by_prompt[pid]
            random.Random(f"{SEED}{name}{pid}").shuffle(options)
            for r in options:  # the first answer long enough to test
                text = trim_to_whole_sentences(canonicalise(r["text"]))
                if versions(text, toks):
                    raw[name].append((f"{pid}:{r['pool_index']}", text, pid))
                    break
    return raw


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--detectors", nargs="+", default=list(DETECTORS))
    args = parser.parse_args()
    from transformers import AutoTokenizer

    from ai_detector import load_classifier

    toks = [AutoTokenizer.from_pretrained(PROJECT / "models" / m) for m in ("distilbert", "qwen3-variable")]
    toks.append(AutoTokenizer.from_pretrained("FacebookAI/roberta-base"))
    sets = {}
    for name, rows in build_sets(toks).items():
        random.Random(SEED).shuffle(rows)
        kept = []
        for key, text, group in rows:
            v = versions(text, toks)
            if v:
                kept.append({"id": key, "group": group, "versions": v})
            if len(kept) == LIMIT:
                break
        sets[name] = kept
    print({k: len(v) for k, v in sets.items()}, flush=True)
    path = OUT / "evaluation.json"
    report = json.loads(path.read_text()) if path.exists() else {}
    for det in args.detectors:
        registry, artifact = DETECTORS[det]
        clf = load_classifier(registry, artifact_path=artifact, device="cuda")
        report[det] = {}
        saved = {}
        for name, rows in sets.items():
            res = {"n": len(rows), "groups": len({r["group"] for r in rows})}
            p_ai = {}
            for v in VERSIONS:
                have = [i for i, r in enumerate(rows) if r["versions"][v]]
                scores = clf.score_many([rows[i]["versions"][v] for i in have], batch_size=16)
                assert all(math.isfinite(p) for p in scores), f"{det} {name} {v}: non-finite score"
                p_ai[v] = dict(zip(have, scores))
                n, k = len(have), sum(p < 0.5 for p in scores)
                res[v] = {"n": n, "human_rate": round(k / n, 4), "ci": wilson(k, n)}
                if v != "original":
                    before = [p_ai["original"][i] < 0.5 for i in have]
                    after = [p < 0.5 for p in scores]
                    flips = sum(x != y for x, y in zip(before, after))
                    res[v] |= {"flips": flips, "flip_rate": round(flips / n, 4), "flip_ci": wilson(flips, n),
                               "flips_to_human": sum(y and not x for x, y in zip(before, after))}
            report[det][name] = res
            saved[name] = [{"id": r["id"], **{v: p_ai[v].get(i) for v in VERSIONS}} for i, r in enumerate(rows)]
        own = ("web_human", "web_ai") if det.endswith("_web") else ("own_human", "own_original_ai", "own_base")
        right = lambda name, v: report[det][name][v]["human_rate"] if name.endswith("human") else 1 - report[det][name][v]["human_rate"]
        gate = {"flips_under_5pct": all(r["ends_cut"]["flips"] < 0.05 * r["ends_cut"]["n"] for r in report[det].values()),
                "sets_failing_flips": [k for k, r in report[det].items() if r["ends_cut"]["flips"] >= 0.05 * r["ends_cut"]["n"]],
                "own_verdicts_right_90pct": all(right(k, v) >= 0.9 for k in own for v in ("original", "ends_cut"))}
        report.setdefault("gates", {})[det] = gate
        (ROOT / f"eval-scores-{det}.json").write_text(json.dumps(saved))
        path.write_text(json.dumps(report, indent=1))
        del clf
        print(det, json.dumps(gate), flush=True)
        for name, r in report[det].items():
            print(f"  {name:18} n={r['n']:4} human {r['original']['human_rate']:.3f} -> cut {r['ends_cut']['human_rate']:.3f}  flips {r['ends_cut']['flip_rate']:.3f} {r['ends_cut']['flip_ci']}"
                  f"  start {r['start_cut']['flip_rate']:.3f} end {r['end_cut']['flip_rate']:.3f} sent {r['sentences_dropped']['flip_rate']:.3f}", flush=True)


if __name__ == "__main__":
    main()
