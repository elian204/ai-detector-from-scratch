#!/usr/bin/env python3
"""Prompts for the base-model and local-instruct text in the AI class. No API.

main   for detectors 1 and 2: questions from rasbt/human-writing-prompts-6k, whose source groups are
       the groups of the training corpus, so a generated text stays in the split of its group
label  for detector 3: ask a local instruct model for a title and a question per web page
web    for detector 3: the writing prompts built from those titles and questions

Held out of `main` entirely: the 173 source groups of the 180-prompt pool, and half of the test
groups, which are written to reserved-step2-prompts.json as the fresh prompts of step 2.
"""

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
SEED = 20261230
PER_CELL = {"train": 1500, "validation": 150, "test": 150}
WEB_SPLIT = {"train": 6000, "validation": 700, "test": 700}
WEB_TRAIN_USED = 5000  # labels exist for 6000; 5000 keep the local 7B models under two hours
MODELS = {"0.6b": "Qwen/Qwen3-0.6B-Base", "4b": "Qwen/Qwen3-4B-Base"}
GENRE = {
    "stackexchange": "a forum post", "openstax": "an introductory textbook", "wikimedia": "an encyclopedia article",
    "gutenberg": "an older book", "arxiv": "a research paper", "plos": "a journal article", "pmc": "a journal article",
    "arxiv-preprints": "a research paper",
}


def unit(*parts):
    return int.from_bytes(hashlib.sha256(":".join(map(str, parts)).encode()).digest()[:6], "big") / 2**48


def qa_prompt(question, rng):
    words = rng.choice([100, 200, 200, 300, 400])
    return rng.choice([
        f"Write a standalone answer to the question below in approximately {words} words. Return only the answer.\n\nQuestion: {question}\n\nAnswer:",
        f"Question: {question}\n\nAnswer:",
        f"Q: {question}\nA:",
        f"{question}\n\n",
    ])


def doc_prompt(title, topic, genre, rng):
    return rng.choice([
        f"# {title}\n\n",
        f"{title}\n\nIntroduction\n\n",
        f"The following passage is taken from {genre} about {topic}.\n\n",
        f"Title: {title}\nType: {genre.split(' ', 1)[1]}\n\nText:\n",
    ])


def settings(rng):
    return rng.choice([{"temperature": 0.8, "top_p": 0.9}, {"temperature": 1.0, "top_p": 0.95}])


def write(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(path, len(rows))


def pool_prompt_ids():
    ids = set()
    for name in ("eval", "train"):
        for line in (PROJECT / f"results/grpo-length-200/{name}-pool.jsonl").open():
            ids.add(json.loads(line)["prompt_id"])
    return ids


def build_main(out):
    from datasets import load_dataset

    prompts = load_dataset("rasbt/human-writing-prompts-6k")
    rows = [r for split in prompts for r in prompts[split]]
    pool = pool_prompt_ids()
    pool_groups = {r["group_id"] for r in rows if r["prompt_id"] in pool}
    reserved = {g for g in {r["group_id"] for r in rows if r["split"] == "test"} if unit(SEED, "reserve", g) < 0.5}
    (out / "excluded-groups.json").write_text(json.dumps({"pool": sorted(pool_groups), "reserved_step2": sorted(reserved)}, indent=1))
    (out / "reserved-step2-prompts.json").write_text(
        json.dumps([r for r in rows if r["group_id"] in reserved], indent=1, ensure_ascii=False))
    rng = random.Random(SEED)
    jobs = {k: [] for k in MODELS}
    for split, quota in PER_CELL.items():
        usable = [r for r in rows if r["split"] == split and r["group_id"] not in pool_groups | reserved]
        rng.shuffle(usable)
        cells = [(m, k) for m in MODELS for k in ("qa", "doc")]
        for c, (size, kind) in enumerate(cells):
            for i in range(quota):  # neighbouring cells take different prompts; small splits wrap around
                r = usable[(c * quota + i) % len(usable)]
                genre = GENRE.get(r["source_collection"], "a blog post")
                title = r["source_title"] if r["source_collection"] not in ("stackexchange", "gutenberg") else r["broad_topic"].capitalize()
                title = re.sub(r"<[^>]+>|📖\s*|^Chapter \d+:?\s*", "", title).strip()
                prompt = qa_prompt(r["prompt"], rng) if kind == "qa" else doc_prompt(title, r["broad_topic"], genre, rng)
                jobs[size].append({"id": f"{split}:{size}:{kind}:{i}", "split": split, "kind": kind, "model": MODELS[size],
                                   "group_id": r["group_id"], "source_collection": r["source_collection"],
                                   "prompt_id": r["prompt_id"], "prompt": prompt, "chat": False, "max_new_tokens": 480, **settings(rng)})
    for size, rows_ in jobs.items():
        write(out / f"main-{size}.jsonl", rows_)


def web_pages(out):
    pages = [json.loads(line) for line in (out.parent / "fineweb" / "pages.jsonl").open()]
    start, chosen = 0, []
    for split, n in WEB_SPLIT.items():  # one page per site, so a split by page is a split by site
        chosen += [{**p, "split": split} for p in pages[start : start + n]]
        start += n
    return chosen


def build_label(out):
    rows = []
    for p in web_pages(out):
        passage = " ".join(" ".join(p["paragraphs"]).split()[:220])
        rows.append({"id": p["id"], "split": p["split"], "model": "Qwen/Qwen2.5-7B-Instruct", "chat": True, "temperature": 0.7,
                     "top_p": 0.9, "max_new_tokens": 70,
                     "prompt": f"Passage:\n{passage}\n\nGive a short title for a text on this subject, and one question that such a text would answer. "
                               "Do not mention the passage. Reply in exactly two lines:\nTITLE: ...\nQUESTION: ..."})
    write(out / "web-label.jsonl", rows)


def build_web(out):
    labels = {r["id"]: r["text"] for r in map(json.loads, (line for f in (out.parent / "gen").glob("web-label*.jsonl") for line in f.open()))}
    rng = random.Random(SEED + 1)
    generators = [("qwen7b", "Qwen/Qwen2.5-7B-Instruct", 0.20), ("falcon7b", "tiiuae/falcon-7b-instruct", 0.10),
                  ("0.6b", MODELS["0.6b"], 0.35), ("4b", MODELS["4b"], 0.35)]
    jobs, bad = {g[0]: [] for g in generators}, 0
    pages = web_pages(out)
    pages = [p for i, p in enumerate(pages) if p["split"] != "train" or i < WEB_TRAIN_USED]
    extra = [dict(p, again=True) for p in pages if unit(SEED, "again", p["id"]) < 0.25]  # spare texts for matching
    for p in pages + extra:
        m = re.search(r"TITLE:\s*(.+?)\s*\n+\s*QUESTION:\s*(.+)", labels.get(p["id"], ""))
        if not m:
            bad += 1
            continue
        title, question = m.group(1).strip(' "*'), m.group(2).strip(' "*')
        name, model, _ = rng.choices(generators, weights=[g[2] for g in generators])[0]
        kind = rng.choice(["qa", "doc"])
        genre = rng.choice(["a web article", "an educational website", "a blog post", "a magazine article"])
        if name in ("qwen7b", "falcon7b"):
            words = rng.choice([150, 250, 350])
            prompt = (f"Answer this question in about {words} words of plain prose: {question}" if kind == "qa"
                      else f"Write {genre.replace('an educational website', 'a page for an educational website')} of about {words} words titled \"{title}\". Plain prose, no headings or lists.")
            row = {"chat": True, "temperature": rng.choice([0.7, 1.0]), "top_p": 0.95, "max_new_tokens": 500}
        else:
            prompt = qa_prompt(question, rng) if kind == "qa" else doc_prompt(title, title, genre, rng)
            row = {"chat": False, "max_new_tokens": 480, **settings(rng)}
        jobs[name].append({"id": f"{p['id']}{':2' if p.get('again') else ''}", "split": p["split"], "kind": kind, "model": model,
                           "group_id": p["site"], "source_collection": "web", "prompt": prompt, **row})
    print("pages without a usable label", bad)
    for name, rows in jobs.items():
        write(out / f"web-{name}.jsonl", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=("main", "label", "web"))
    parser.add_argument("--out", type=Path, default=Path("/data1/eli-bogdanov/clean_detectors_v1/prompts"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    {"main": build_main, "label": build_label, "web": build_web}[args.what](args.out)
