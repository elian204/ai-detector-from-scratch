#!/usr/bin/env python3
"""Questions, prompts and human reference texts for step 2. No model, no API.

questions  freeze the two question sets (results/clean-detectors/step2/questions.json)
prompts    write one generation file per model, only from the frozen questions

Set "reserved": 200 of the 541 prompts reserved before detector training, one per source document.
Set "eli5": 200 real questions from Reddit's ELI5, each with a complete human answer of 150-300 words.
The human answers stay outside the repository; it holds their Reddit comment ids and hashes.
"""

import argparse
import hashlib
import importlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT / "src"), str(Path(__file__).parent)]
from textops import canonicalise, drop_first_and_last_sentence, mostly_latin, sentence_window, trim_to_whole_sentences

items_ = importlib.import_module("09_score_report_sets")
ROOT, jsonl, words = items_.ROOT, items_.jsonl, items_.words
OUT, DATA = PROJECT / "results/clean-detectors/step2", ROOT / "step2"
SEED, N = 20270101, 200
LOW, HIGH, MAX_TOKENS = 150, 300, 511
BINS = ((150, 199), (200, 249), (250, 300))
PER_BIN, REFERENCE_PER_BIN = (67, 67, 66), 400  # human answers of the ELI5 questions, spread evenly over the lengths
MODELS = {"0.6b": ("Qwen/Qwen3-0.6B-Base", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"), "4b": ("Qwen/Qwen3-4B-Base", "906bfd4b4dc7f14ee4320094d8b41684abff8539"),
          "8b": ("Qwen/Qwen3-8B-Base", "49e3418fbbbca6ecbdf9608b4d22e5a407081db4")}
SETTINGS = {"t0.8": {"temperature": 0.8, "top_p": 0.9}, "t1.0": {"temperature": 1.0, "top_p": 0.95}}
FRAMINGS = {
    "current": "Write a standalone answer to the question below in approximately 200 words. Return only the answer.\n\nQuestion: {q}\n\nAnswer:",
    "S": "Title: {q}\nType: blog post\n\nText:\n",
    "N1": "From the letters page of a weekly general-interest magazine.\n\nA reader asks: {q}\n\nOur correspondent replies:",
    "N2": "Course handout, week 6\n\nReading before the next class: a short explanation of the question \"{q}\"\n\n",
}
ANSWERS, NEW_TOKENS = 2, 512
NOT_AN_ANSWER = re.compile(r"https?:|www\.|URL_|\bedit(?:ed)?\b|\beli5\b|reddit|\br/\w|\bthis (?:sub|thread)\b|\bother (?:answers|comments|replies|posters|commenters)\b|\b(?:up|down)vot|\bOP\b|\[deleted\]|\[removed\]|(?m:^\s*(?:>|&gt;))", re.I)


def key(*parts):
    return hashlib.sha256(":".join(map(str, (SEED, *parts))).encode()).hexdigest()


def included_models():
    """All three, unless run.json records a model that was dropped and why."""
    path = OUT / "run.json"
    dropped = json.loads(path.read_text())["dropped"] if path.exists() else {}
    return [m for m in MODELS if m not in dropped]


def reserved_questions():
    groups = defaultdict(list)
    for r in json.loads((ROOT / "prompts/reserved-step2-prompts.json").read_text()):
        groups[r["group_id"]].append(r)
    picked = [min(rows, key=lambda r: key("prompt", r["prompt_id"])) for rows in groups.values()]
    picked = sorted(picked, key=lambda r: key("group", r["group_id"]))[:N]
    return [{"qid": f"reserved:{r['prompt_id']}", "set": "reserved", "question": r["prompt"], "group": r["group_id"],
             "source": r["source_collection"]} for r in picked]


def eli5_candidates(trained_on, tokens):
    """One complete human answer of 150-300 words per question. Questions with body text are left out: the title must stand alone."""
    import pyarrow.parquet as pq

    # Texts already scored in step 1 are left out: their ids index this same sorted list.
    pairs = pq.read_table(ROOT / "unseen/eli5_pairs.parquet")
    step1 = sorted({t for t in pairs.column("answer").to_pylist() if "http" not in t and "URL_" not in t})
    used = set().union(*(items_.Builder.shingles(canonicalise(step1[int(r["group"].split(":")[1])])) for r in jsonl(items_.ITEMS) if r.get("source") == "eli5"))
    # The fuller copy has its titles in lower case. The step 1 copy has the same titles as they were written.
    tidy = lambda t: " ".join(re.sub(r"^\W*(?:e?li5\b)?[^\w\"'$(]*", "", canonicalise(t), flags=re.I).split())
    written = {}
    for t in map(tidy, pairs.column("question").to_pylist()):
        written.setdefault(t.lower(), t)
    drops, by_question = Counter(), defaultdict(list)
    for part in (0, 1):
        for post in pq.read_table(ROOT / f"unseen/eli5_full_{part}.parquet", columns=["q_id", "title", "selftext", "subreddit", "answers"]).to_pylist():
            if post["subreddit"] != "explainlikeimfive" or (post["selftext"] or "").strip():
                continue
            q = written.get(tidy(post["title"]).lower(), "")
            for a_id, score, a in zip(*(post["answers"][k] for k in ("a_id", "score", "text"))):
                text = canonicalise(a)
                if not LOW <= words(text) <= HIGH:
                    continue
                reason = ("title as written not found" if not q else
                          "already used in step 1" if items_.Builder.shingles(text) & used else
                          "link, edit note, quote or Reddit talk" if NOT_AN_ANSWER.search(a) or NOT_AN_ANSWER.search(q) else
                          "not a question of 5-40 words" if not (q.endswith("?") and 5 <= words(q) <= 40) else
                          "score under 2" if score < 2 else
                          "unfinished end" if trim_to_whole_sentences(text) != text else
                          "script or tokens" if not mostly_latin(text) or tokens(text) > MAX_TOKENS else
                          "shares 30 words with a training text" if items_.Builder.shingles(text) & trained_on else None)
                if reason:
                    drops[reason] += 1
                    continue
                by_question[q.lower()].append({"row": a_id, "question": q[0].upper() + q[1:], "text": text, "words": words(text)})
    rows = [min(v, key=lambda r: key("answer", r["row"])) for v in by_question.values()]
    print("ELI5 answers of 150-300 words dropped:", dict(drops), "| questions left:", len(rows))
    return sorted(rows, key=lambda r: key("eli5", r["row"])), dict(drops)


def reserved_reference(trained_on, tokens, groups):
    """Human passages from the same source documents as the reserved questions, none sharing 30 words in a row with training text."""
    from datasets import load_dataset

    out = []
    for r in load_dataset("rasbt/human-vs-ai-50k", split="test"):
        if r["label"] != 0 or r["group_id"] not in groups:
            continue
        inner = drop_first_and_last_sentence(canonicalise(r["text"]))
        for low, high in BINS:
            if not inner or words(inner) < low or not mostly_latin(inner):
                continue
            rng = random.Random(key("window", r["id"], low))
            for _ in range(8):
                text = sentence_window(inner, rng.randint(low, min(high, words(inner))), rng)
                if low <= words(text) <= high and tokens(text) <= MAX_TOKENS and not items_.Builder.shingles(text) & trained_on:
                    out.append({"id": f"reserved:{r['id']}:{low}", "role": "reserved_reference", "group": r["group_id"],
                                "source": r["source_collection"], "text": text, "words": words(text)})
                    break
    return out


def build_questions():
    builder = items_.Builder()
    reserved = reserved_questions()
    rows, drops = eli5_candidates(builder.trained_on, builder.tokens)
    in_bin = {b: [r for r in rows if b[0] <= r["words"] <= b[1]] for b in BINS}
    chosen = [r for b, n in zip(BINS, PER_BIN) for r in in_bin[b][:n]]
    eli5 = [{"qid": f"eli5:{r['row']}", "set": "eli5", "question": r["question"], "group": f"eli5:{r['row']}", "source": "eli5",
             "human_words": r["words"], "human_sha256": hashlib.sha256(r["text"].encode()).hexdigest()} for r in chosen]
    human = [{"id": f"eli5:{r['row']}", "role": "eli5_answer", "group": f"eli5:{r['row']}", "source": "eli5", "text": r["text"], "words": r["words"]} for r in chosen]
    for b, n in zip(BINS, PER_BIN):
        human += [{"id": f"eli5:{r['row']}", "role": "eli5_reference", "group": f"eli5:{r['row']}", "source": "eli5", "text": r["text"], "words": r["words"]} for r in in_bin[b][n : n + REFERENCE_PER_BIN]]
    human += reserved_reference(builder.trained_on, builder.tokens, {r["group"] for r in reserved})
    assert len(reserved) == len(eli5) == N and len({r["group"] for r in reserved}) == N
    DATA.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in human)
    (DATA / "human.jsonl").write_text(body)
    info = {"seed": SEED, "eli5_dropped": drops, "eli5_questions_eligible": {f"{a}-{b}": len(v) for (a, b), v in in_bin.items()}, "human_texts": dict(Counter(r["role"] for r in human)),
            "human_jsonl_sha256": hashlib.sha256(body.encode()).hexdigest(), "questions": reserved + eli5}
    (OUT / "questions.json").write_text(json.dumps(info, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in info.items() if k != "questions"}, indent=1))


def build_prompts():
    questions = json.loads((OUT / "questions.json").read_text())["questions"]
    for size, (model, revision) in MODELS.items():
        rows = [{"id": f"{size}|{q['qid']}|{f}|{s}|{a}", "qid": q["qid"], "set": q["set"], "size": size, "framing": f, "setting": s, "answer": a,
                 "model": model, "revision": revision, "chat": False, "prompt": template.replace("{q}", q["question"]), "max_new_tokens": NEW_TOKENS, **setting}
                for q in questions for f, template in FRAMINGS.items() for s, setting in SETTINGS.items() for a in range(ANSWERS)]
        assert len({r["id"] for r in rows}) == len(rows) == 2 * N * len(FRAMINGS) * len(SETTINGS) * ANSWERS
        (DATA / f"prompts-{size}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        print(size, len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=("questions", "prompts"))
    {"questions": build_questions, "prompts": build_prompts}[parser.parse_args().what]()
