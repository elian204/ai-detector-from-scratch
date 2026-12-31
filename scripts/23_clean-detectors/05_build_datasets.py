#!/usr/bin/env python3
"""Paired training, validation and test sets for the clean detectors.

Every text of both classes goes through the same steps: canonicalise, drop the first and the last
sentence, take a run of whole sentences. Dropping them from complete texts too matters: only the AI
class has real openings, so keeping them would replace one giveaway with another.

Both classes draw their windows independently, by the same call. Each human window is then paired,
without replacement, with an AI window of the same split, the same source collection and the same
length within 10%. Texts left over draw a new window and try again. Both members of a pair lose the
same number of words at the same ends, so crop rate, source and length carry no label information.
Every window fits the 512-token detectors whole, so training never cuts an end by itself.

corpus "main" = rasbt/human-vs-ai-50k plus the base-model text (detectors 1 and 2)
corpus "web"  = pre-2019 web pages against local-model text on the same subjects (detector 3)
"""

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from textops import canonicalise, crop_pair, drop_first_and_last_sentence, mostly_latin, sentence_window

ROOT = Path("/data1/eli-bogdanov/clean_detectors_v1")
SEED = 20261230
CROP_RATE = 0.35  # per end, independent
MIN_WORDS, MIN_CROPPED = 40, 25
TOLERANCE = 0.10


def words(text):
    return len(text.split())


def prepare(rows):
    out = []
    for r in rows:
        text = drop_first_and_last_sentence(canonicalise(r["raw"]))
        if text and words(text) >= MIN_WORDS and mostly_latin(text):
            out.append({k: v for k, v in r.items() if k != "raw"} | {"body": text, "n": words(text)})
    return out


def draw_target(rng):
    if rng.random() < 0.5:
        return rng.randint(150, 250)  # the length the study scores
    return round(math.exp(rng.uniform(math.log(MIN_WORDS), math.log(450))))


def load_main():
    from datasets import load_dataset

    ds = load_dataset("rasbt/human-vs-ai-50k")
    human, ai = [], []
    for split in ds:
        for r in ds[split].select_columns(["id", "text", "label", "group_id", "source_collection", "generator_model"]):
            row = {"id": f"rasbt:{r['id']}", "raw": r["text"], "split": split, "group": r["group_id"],
                   "source": r["source_collection"], "origin": "human" if r["label"] == 0 else "original_ai",
                   "generator": r["generator_model"]}
            (ai if r["label"] else human).append(row)
    ai += load_generated("main", ("0.6b", "4b"))
    excluded = json.loads((ROOT / "prompts/excluded-groups.json").read_text())
    excluded = set(excluded["pool"]) | set(excluded["reserved_step2"])  # neither the pool nor step 2 may appear anywhere
    return [r for r in human if r["group"] not in excluded], [r for r in ai if r["group"] not in excluded]


def load_generated(prefix, names):
    rows = []
    for name in names:
        lines = [line for path in sorted((ROOT / "gen").glob(f"{prefix}-{name}*.jsonl")) for line in path.open()]
        generated = list(map(json.loads, lines))
        train_prompts = {r["prompt"] for r in generated if r["split"] == "train"}
        for r in generated:
            if r["split"] != "train" and r["prompt"] in train_prompts:
                continue
            rows.append({"id": f"gen:{prefix}:{r['id']}", "raw": r["text"], "split": r["split"], "group": r["group_id"],
                         "source": r["source_collection"], "generator": r["model"],
                         "origin": f"base_{name}_{r['kind']}" if name in ("0.6b", "4b") else f"instruct_{name}"})
    return rows


def load_web():
    split_of = {}  # only the pages that were given a writing prompt
    for path in (ROOT / "prompts").glob("web-*.jsonl"):
        if path.stem != "web-label":
            split_of |= {r["group_id"]: r["split"] for r in map(json.loads, path.open())}
    human = []
    for line in (ROOT / "fineweb/pages.jsonl").open():
        p = json.loads(line)
        if p["site"] in split_of:
            human.append({"id": f"web:{p['id']}", "raw": "\n\n".join(p["paragraphs"]), "split": split_of[p["site"]],
                          "group": p["site"], "source": "web", "origin": "human", "generator": None})
    return human, load_generated("web", ("qwen7b", "falcon7b", "0.6b", "4b"))


def drop_shared_passages(rows, size=30):
    """Remove held-out texts that share 30 consecutive words with a training text, and exact repeats."""
    seen_train, kept, dropped, bodies = set(), [], Counter(), set()
    for split in ("train", "validation", "test"):
        for r in (r for r in rows if r["split"] == split):
            tokens = r["body"].lower().split()
            shingles = {hash(" ".join(tokens[i : i + size])) for i in range(max(1, len(tokens) - size + 1))}
            if r["body"] in bodies or (split != "train" and shingles & seen_train):
                dropped[f"{split}:{r['origin']}"] += 1
                continue
            bodies.add(r["body"])
            kept.append(r)
            if split == "train":
                seen_train |= shingles
    return kept, dropped


class Windows:
    def __init__(self, rng):
        from transformers import AutoTokenizer

        self.rng = rng
        self.toks = [AutoTokenizer.from_pretrained(m) for m in ("distilbert/distilbert-base-uncased", "FacebookAI/roberta-base")]

    def draw(self, row):
        """One window, by the same rule for every text, or None."""
        text = sentence_window(row["body"], min(draw_target(self.rng), row["n"]), self.rng)
        fits = words(text) >= MIN_WORDS and all(len(t(text, truncation=False, verbose=False)["input_ids"]) <= 512 for t in self.toks)
        return text if fits else None


def match(human, ai, windows, rounds=8):
    """Pairs within 10% in length, from lists of one split and source. Returns pairs and leftovers."""
    pairs, human, ai = [], list(human), list(ai)
    for _ in range(rounds):
        if not human or not ai:
            break
        sides = []
        for rows in (human, ai):
            drawn = [(words(w), i, w) for i, w in ((i, windows.draw(r)) for i, r in enumerate(rows)) if w]
            sides.append(sorted(drawn, key=lambda d: d[:2]))
        used_h, used_a, i, j = set(), set(), 0, 0
        while i < len(sides[0]) and j < len(sides[1]):
            (n, h, hw), (m, a, aw) = sides[0][i], sides[1][j]
            if abs(n - m) <= TOLERANCE * max(n, m):
                pairs.append(((human[h], hw), (ai[a], aw)))
                used_h.add(h), used_a.add(a)
                i, j = i + 1, j + 1
            elif n < m:
                i += 1
            else:
                j += 1
        human = [r for k, r in enumerate(human) if k not in used_h]
        ai = [r for k, r in enumerate(ai) if k not in used_a]
        windows.rng.shuffle(human), windows.rng.shuffle(ai)
    return pairs, human


def build(human, ai, base_share, rng):
    windows = Windows(rng)
    cells = defaultdict(lambda: {"human": [], "original": [], "generated": []})
    for r in human:
        cells[(r["split"], r["source"])]["human"].append(r)
    for r in ai:
        cells[(r["split"], r["source"])]["original" if r["origin"] == "original_ai" else "generated"].append(r)
    out, unmatched = {s: [] for s in ("train", "validation", "test")}, Counter()
    for (split, source), cell in sorted(cells.items()):
        for rows in cell.values():
            rng.shuffle(rows)
        k = round(base_share * len(cell["human"]))
        pairs, left = match(cell["human"][:k], cell["generated"], windows)
        more, left = match(cell["human"][k:] + left, cell["original"], windows)
        unmatched[split] += len(left)
        for number, ((h, h_text), (a, a_text)) in enumerate(pairs + more):
            texts, crops = (h_text, a_text), []
            for side in ("start", "end"):
                if rng.random() < CROP_RATE:
                    new = crop_pair(*texts, side, rng)
                    if new and all(words(t) >= MIN_CROPPED for t in new) and abs(words(new[0]) - words(new[1])) <= TOLERANCE * max(map(words, new)):
                        texts, crops = new, crops + [side]
            for label, (row, clean) in enumerate(((h, h_text), (a, a_text))):
                out[split].append({"id": row["id"], "pair": f"{split}:{source}:{number}", "label": label, "text": texts[label], "clean_text": clean,
                                   "crops": crops, "origin": row["origin"], "generator": row["generator"], "source": source,
                                   "group": row["group"], "words": words(texts[label])})
    return out, unmatched


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus", choices=("main", "web"))
    args = parser.parse_args()
    rng = random.Random(SEED)
    human, ai = load_main() if args.corpus == "main" else load_web()
    raw_counts = Counter(r["origin"] for r in human + ai)
    rows, dropped = drop_shared_passages(prepare(human + ai))
    human, ai = [r for r in rows if r["origin"] == "human"], [r for r in rows if r["origin"] != "human"]
    pairs, unmatched = build(human, ai, 0.35 if args.corpus == "main" else 1.0, rng)
    report = {"raw": raw_counts, "usable_after_trimming": Counter(r["origin"] for r in human + ai), "dropped_as_shared_or_repeated": dropped, "unmatched_humans": unmatched}
    groups = {}
    for split, rows in pairs.items():
        path = ROOT / f"data/{args.corpus}-{split}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        groups[split] = {r["group"] for r in rows}
        report[split] = {"rows": len(rows), "origin": Counter(r["origin"] for r in rows), "crops": Counter("+".join(r["crops"]) or "none" for r in rows if r["label"]),
                         "source": Counter(r["source"] for r in rows if r["label"]),
                         "median_words": {k: sorted(r["words"] for r in rows if r["label"] == k)[len(rows) // 4] for k in (0, 1)}}
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        assert not groups[a] & groups[b], f"groups shared by {a} and {b}"
    print(json.dumps(report, indent=1))
    out = Path(__file__).resolve().parents[2] / "results/clean-detectors"
    (out / f"dataset-{args.corpus}.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
