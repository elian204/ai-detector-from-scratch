#!/usr/bin/env python3
"""Texts and scores behind the step 1 report. No training, no API. Tables are made by 10_report_tables.py.

build  write one list of texts, all held out from every clean detector
score  score that list with one detector (P(AI) for every text)

Parts of the list
  human    held-out human text by source: the test split of the main corpus, detector 3's test websites,
           and two sources that no detector saw (ELI5 forum answers, CNN/DailyMail news)
  ai       held-out AI text: the original AI class, and base and instruct text by model and prompt type
  ladder   the original AI test texts, cut the same way at each stage of the cleaning
  pool     one answer per prompt from the two answer pools, raw and cleaned
  step2_shape  generated text cut to the shape of a step 2 answer: whole sentences from the start, 150 to 300 words
  trained  the saved answers of the trained runs and their matched base answers, raw and cleaned

human and ai texts are taken once per document and length band, in two forms: "window" (whole sentences from
the inside, first and last sentence of the document dropped, as in training) and "opening" (whole sentences
from the real start; not for the main human corpus, whose texts mostly start mid-sentence already).
"""

import argparse
import importlib
import json
import random
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT / "src"), str(Path(__file__).parent)]

from textops import (canonicalise, cut_both_ends, drop_first_and_last_sentence, ends_mid_sentence, mostly_latin,
                     sentence_window, sentence_word_ranges, slice_words, trim_to_whole_sentences)

evaluate = importlib.import_module("08_evaluate")
datasets_ = importlib.import_module("05_build_datasets")
ROOT, SEED, jsonl = evaluate.ROOT, 20261231, evaluate.jsonl
ITEMS = ROOT / "report-items.jsonl"
BANDS = ((30, 60), (61, 119), (120, 300), (301, 400))
RUNS = {"T1": ("grpo-length-200-t1", ("0020", "0040")), "rank": ("grpo-length-200-rank-t1", ("0020", "0040")),
        "std_floor_w0.3": ("grpo-length-200-floor-w03", ("0020",))}


def words(text):
    return len(text.split())


def opening(text, target):
    """Whole sentences from the start, up to `target` words."""
    ends = [last for _, last in sentence_word_ranges(text) if last <= target]
    return slice_words(text, 0, ends[-1]) if ends else ""


class Builder:
    def __init__(self):
        from transformers import AutoTokenizer

        self.toks = [AutoTokenizer.from_pretrained(PROJECT / "models" / m) for m in ("distilbert", "qwen3-variable")]
        self.toks.append(AutoTokenizer.from_pretrained("FacebookAI/roberta-base"))
        self.trained_on = set()
        for corpus in ("main", "web"):
            for r in jsonl(ROOT / f"data/{corpus}-train.jsonl"):
                self.trained_on |= self.shingles(r["clean_text"])
        self.items, self.shared = [], 0

    @staticmethod
    def shingles(text, size=30):
        t = text.lower().split()
        return {hash(" ".join(t[i : i + size])) for i in range(max(1, len(t) - size + 1))}

    def tokens(self, text):
        return max(len(t(text, verbose=False)["input_ids"]) for t in self.toks)

    def distilbert_tokens(self, text):
        return len(self.toks[0](text, verbose=False)["input_ids"])

    def add(self, text, **info):
        cut = cut_both_ends(text)
        self.items.append(info | {"text": text, "cut": cut, "words": words(text), "words_cut": words(cut) if cut else None,
                                  "tokens": self.tokens(text), "distilbert_tokens": self.distilbert_tokens(text), "ends_mid": ends_mid_sentence(text)})

    def by_band(self, raw, key, forms=("window", "opening"), **info):
        clean = canonicalise(raw)
        if not mostly_latin(clean):
            return
        bodies = {"window": drop_first_and_last_sentence(clean), "opening": trim_to_whole_sentences(clean)}
        for form in forms:
            body = bodies[form]
            for low, high in BANDS:
                if not body or words(body) < low:
                    continue
                rng = random.Random(f"{SEED}{key}{form}{low}")
                for _ in range(8):
                    target = rng.randint(low, min(high, words(body)))
                    text = sentence_window(body, target, rng) if form == "window" else opening(body, target)
                    if low <= words(text) <= high and self.tokens(text) <= 511:
                        if self.shingles(text) & self.trained_on:
                            self.shared += 1
                        else:
                            self.add(text, id=key, form=form, band=low, **info)
                        break


def build():
    import pyarrow.parquet as pq
    from datasets import load_dataset

    b = Builder()
    excluded = json.loads((ROOT / "prompts/excluded-groups.json").read_text())
    excluded = set(excluded["pool"]) | set(excluded["reserved_step2"])
    test = [r for r in load_dataset("rasbt/human-vs-ai-50k", split="test") if r["group_id"] not in excluded]
    for r in test:
        info = {"key": f"main:{r['id']}", "group": r["group_id"], "source": r["source_collection"]}
        if r["label"] == 0:
            b.by_band(r["text"], forms=("window",), part="human", corpus="main", **info)
        else:
            b.by_band(r["text"], part="ai", corpus="main", model="original_ai", kind=r["generator_model"], **info)
            stages = {"raw": r["text"], "canonical": canonicalise(r["text"]),
                      "raw_inner": drop_first_and_last_sentence(r["text"]), "canonical_inner": drop_first_and_last_sentence(canonicalise(r["text"]))}
            for stage, text in stages.items():
                if text and words(text) >= 30 and stages["canonical_inner"]:
                    b.add(text, part="ladder", stage=stage, id=info["key"], group=info["group"], source=info["source"])
    human, _ = datasets_.load_web()
    corpus_of = {f"web:{p['id']}": p["corpus"] for p in jsonl(ROOT / "fineweb/pages.jsonl")}
    for r in human:
        if r["split"] == "test":
            b.by_band(r["raw"], r["id"], part="human", corpus="web", group=r["group"], source=corpus_of[r["id"]])
    for name, column, take in (("eli5_pairs", "answer", 700), ("cnn_test", "article", 400)):
        rows = [t for t in pq.read_table(ROOT / f"unseen/{name}.parquet").column(column).to_pylist() if "http" not in t and "URL_" not in t]
        rng = random.Random(f"{SEED}{name}")
        rows = sorted(set(rows))
        # Longer ELI5 answers are rare, so half of the sample is drawn from those of 120 words or more.
        first = rng.sample(range(len(rows)), take // 2)
        left = sorted(set(range(len(rows))) - set(first))
        for i in first + rng.sample([j for j in left if words(rows[j]) >= 120], take // 2):
            b.by_band(rows[i], f"{name}:{i}", part="human", corpus="unseen", group=f"{name}:{i}", source=name.split("_")[0])
    kinds = {}
    for path in (ROOT / "prompts").glob("*-*.jsonl"):
        for r in jsonl(path):
            kinds[(path.stem.split("-")[0], r["id"])] = r.get("kind")
    for corpus, names in (("main", ("0.6b", "4b")), ("web", ("0.6b", "4b", "qwen7b", "falcon7b"))):
        for name in names:
            for r in datasets_.load_generated(corpus, (name,)):
                if r["split"] == "test" and r["group"] not in excluded:
                    info = {"corpus": corpus, "model": name, "kind": kinds[(corpus, r["id"].split(":", 2)[2])], "group": r["group"], "source": r["source"]}
                    b.by_band(r["raw"], r["id"], part="ai", **info)
                    # The draft step 2 rule: whole sentences from the start, up to 300 words, nothing under 150.
                    whole = trim_to_whole_sentences(canonicalise(r["raw"]))
                    text = opening(whole, 300) if mostly_latin(whole) else ""
                    if words(text) >= 150 and b.tokens(text) <= 511:
                        b.add(text, part="step2_shape", id=r["id"], shortened=text != whole, **info)
    raw_pool = {}
    for name, files in (("pool_4b", ["grpo-pool-4b/pool.jsonl"]), ("pool_0.6b", ["grpo-length-200/eval-pool.jsonl", "grpo-length-200/train-pool.jsonl"])):
        for f in files:
            for r in jsonl(PROJECT / "results" / f):
                raw_pool[(name, f"{r['prompt_id']}:{r['pool_index']}")] = r["text"]
    sets = evaluate.build_sets(b.toks)
    for name in ("pool_4b", "pool_0.6b"):
        for key, text, group in sets[name]:
            for stage, t in (("raw", raw_pool[(name, key)]), ("cleaned", text)):
                b.add(t, part="pool", source=name, stage=stage, id=key, group=group)
    for run, (folder, steps) in RUNS.items():
        for step in steps:
            for r in jsonl(PROJECT / "results" / folder / f"eval-step-{step}.jsonl"):
                saved = {"trained": (r["text"], r["z"], r["distilbert"]), "base": (r["base_text"], r["base_z"], r["base_distilbert"])}
                for side, (raw, z, p) in saved.items():
                    for stage, t in (("raw", raw), ("cleaned", trim_to_whole_sentences(canonicalise(raw)))):
                        b.add(t, part="trained", run=f"{run}@{int(step)}", side=side, stage=stage, id=r["prompt_id"], group=r["prompt_id"],
                              saved_z=z, saved_distilbert=p, in_band=r["in_band"])
    ITEMS.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in b.items))
    print(len(b.items), "items;", b.shared, "dropped because they share 30 words in a row with a training text")


def score(name):
    import torch

    from ai_detector import load_classifier

    path = ROOT / f"report-scores-{name}.json"
    known = json.loads(path.read_text()) if path.exists() else {}
    wanted = {t for r in jsonl(ITEMS) for t in (r["text"], r["cut"]) if t and t.strip()}
    texts = sorted(wanted - known.keys(), key=lambda t: (len(t), t))
    registry, artifact = evaluate.DETECTORS[name]
    clf = load_classifier(registry, artifact_path=artifact, device="cuda")
    scores = clf.score_many(texts, batch_size=16)
    assert len(scores) == len(texts) and all(s == s for s in scores)
    path.write_text(json.dumps(known | dict(zip(texts, scores)), ensure_ascii=False))
    print("DONE", name, len(texts), torch.cuda.get_device_name(0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=("build", "score"))
    parser.add_argument("--detector", choices=list(evaluate.DETECTORS))
    args = parser.parse_args()
    build() if args.what == "build" else score(args.detector)
