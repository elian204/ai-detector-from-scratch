#!/usr/bin/env python3
"""Human answers for step 3: final test questions, the writer's texts, and texts for hardening the detectors. No API.

build   filter, remove overlap and near-repeats, split. Texts go to the data folder; the repository gets
        counts and hashes (results/clean-detectors/step3/dataset.json)
verify  read the written files again and check every rule of the plan from the start

Rules, in results/clean-detectors/step3/PLAN.md, section 1. The parts are filled in a fixed order, and a later
part gives way to an earlier one: final test, writer validation, writer training, hardening.
"""

import argparse
import glob
import hashlib
import html
import importlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT / "src"), str(Path(__file__).parent)]
from textops import canonicalise, mostly_latin, trim_to_whole_sentences

prompts_ = importlib.import_module("11_step2_prompts")
items_ = prompts_.items_
ROOT, jsonl, words = prompts_.ROOT, prompts_.jsonl, prompts_.words
DATA, OUT = ROOT / "step3", PROJECT / "results/clean-detectors/step3"
HUB = Path(os.environ.get("HF_HOME", "/data1/eli-bogdanov/caches/huggingface")) / "hub"
MINILM = "sentence-transformers/all-MiniLM-L6-v2"
CUTOFF = 1669766400  # 30 November 2022, 00:00 UTC
SKIPPED = ("askhistorians", "changemyview", "legaladvice", "askdocs", "askhr", "askvet")  # long essays, opinions, personal cases
FINAL, VALIDATION, HARD, HARD_VALIDATION = 200, 300, 3000, 300
BETWEEN, WITHIN = 0.65, 0.75
PARTS = ("final", "writer-validation", "writer-train", "hard-validation", "hard-train", "hard-reserve")
USERNAME = re.compile(r"(?<!\w)u/[\w-]{3,}|/u/[\w-]{3,}|/user/[\w-]{3,}|(?<!\w)@[A-Za-z_]\w{2,}", re.I)
ASK_TAG = re.compile(r"^\W*(?:explain(?: it)? like i'?m (?:five|5)(?: years old)?|eli5)\W*", re.I)
tokens_of = lambda t: re.findall(r"[a-z0-9']+", t.lower())
norm = lambda q: " ".join(re.findall(r"[a-z0-9]+", ASK_TAG.sub("", q).lower()))


def run15(text, n=15):
    t = tokens_of(text)
    return {hash(tuple(t[i : i + n])) for i in range(len(t) - n + 1)}


def tidy(title):
    """The question without its forum tag: "ELI5:", "[eli5]" or "Explain like I'm five:"."""
    t = re.sub(r"^\W*(?:e?li5\b)?[^\w\"'$(]*", "", canonicalise(html.unescape(title)), flags=re.I)
    return " ".join(ASK_TAG.sub("", t).split())


def order(post, draw="final"):
    """A fixed random order, another one for each draw. With one order for all, the final test, which takes ELI5 only, would leave its early places to the other communities."""
    return hashlib.sha256(f"step3:{draw}:{post}".encode()).hexdigest()


def load_posts():
    """[(community, post id, question, was its capital spelling known, [(comment id, score, text, time)])]"""
    import pyarrow.parquet as pq

    written = {}
    for t in map(tidy, pq.read_table(ROOT / "unseen/eli5_pairs.parquet").column("question").to_pylist()):
        written.setdefault(t.lower(), t)
    posts = []
    for part in (0, 1):
        for p in pq.read_table(ROOT / f"unseen/eli5_full_{part}.parquet", columns=["q_id", "title", "selftext", "subreddit", "answers"]).to_pylist():
            if p["subreddit"] == "AskHistorians" or (p["selftext"] or "").strip():
                continue
            t = tidy(p["title"])
            answers = [(i, s, x, 0) for i, s, x in zip(*(p["answers"][k] for k in ("a_id", "score", "text")))]  # this set ends in 2019
            posts.append((p["subreddit"], p["q_id"], written.get(t.lower(), t), t.lower() in written, answers))
    seen = {p[1] for p in posts}
    (snapshot,) = glob.glob(str(HUB / "datasets--stanfordnlp--SHP/snapshots/*"))
    for folder in sorted(os.listdir(snapshot)):
        by_post = {}
        for f in sorted(glob.glob(f"{snapshot}/{folder}/*.json")) if folder not in SKIPPED else ():
            for r in map(json.loads, open(f)):
                q = by_post.setdefault(r["post_id"], (r["history"], {}))
                for s in "AB":
                    q[1][r[f"c_root_id_{s}"]] = (r[f"score_{s}"], r[f"human_ref_{s}"], r[f"created_at_utc_{s}"])
        posts += [(folder, i, tidy(h), True, [(a, *v) for a, v in found.items()]) for i, (h, found) in by_post.items() if i not in seen]
    return posts, os.path.basename(snapshot)


def earlier_tests():
    """(questions, texts, Reddit post ids) that were used in a test of steps 1 and 2, or to qualify a judge or the chooser."""
    import pyarrow.parquet as pq
    from datasets import load_dataset

    questions, texts = defaultdict(list), []
    questions["step 2"] = [q["question"] for q in json.loads((prompts_.OUT / "questions.json").read_text())["questions"]]
    human = jsonl(ROOT / "step2/human.jsonl")
    used, posts = {r["group"].split(":")[1] for r in human if r["source"] == "eli5"}, set()
    for part in (0, 1):
        for p in pq.read_table(ROOT / f"unseen/eli5_full_{part}.parquet", columns=["q_id", "title", "answers"]).to_pylist():
            if used & set(p["answers"]["a_id"]):
                posts.add(p["q_id"])
                questions["behind the step 2 human answers"].append(p["title"])
    pairs = pq.read_table(ROOT / "unseen/eli5_pairs.parquet").to_pydict()
    step1 = sorted({t for t in pairs["answer"] if "http" not in t and "URL_" not in t})
    items = jsonl(items_.ITEMS)
    first = {step1[int(r["group"].split(":")[1])] for r in items if r.get("source") == "eli5"}
    questions["behind the step 1 ELI5 answers"] = sorted({q for q, a in zip(pairs["question"], pairs["answer"]) if a in first})
    prompts = load_dataset("rasbt/human-writing-prompts-6k")
    pool = importlib.import_module("03_build_prompts").pool_prompt_ids() | {r["prompt_id"] for r in jsonl(PROJECT / "results/grpo-pool-4b/pool.jsonl")}
    pool |= {r["id"] for r in items if r["part"] == "trained"}
    rows = [r for s in prompts for r in prompts[s]]
    questions["step 1 main test and validation, and reserved"] = [r["prompt"] for r in rows if r["split"] != "train"]
    questions["answer pools and trained runs"] = [r["prompt"] for r in rows if r["prompt_id"] in pool]
    for f in (ROOT / "gen").glob("web-label*.jsonl"):
        for r in jsonl(f):
            m = re.search(r"QUESTION:\s*(.+)", r["text"])
            if r["split"] != "train" and m:
                questions["step 1 web test and validation"].append(m.group(1).strip(' "*'))
    gold = json.loads((PROJECT / "results/grpo-judge-methods-heldout-gold.json").read_text())["pairs"]
    primary = json.loads((PROJECT / "results/grpo-pool-4b/judging/primary-pairs.json").read_text())
    bases = jsonl(PROJECT / "results/grpo-base-detector-scores/base-answers.jsonl")
    questions["judge and chooser qualification"] = sorted({r["question"] for r in gold + primary + bases})

    texts += [r["text"] for r in items + human]
    texts += [a[k] for a in jsonl(ROOT / "step2/answers.jsonl") for k in ("raw", "text")]
    texts += [r["text"] for f in (ROOT / "step2").glob("judge-gen-n1*.jsonl") for r in jsonl(f)]
    texts += [a["raw"] for a in jsonl(ROOT / "novelty/n3-answers.jsonl")]
    texts += [r["clean_text"] for c in ("main", "web") for s in ("test", "validation") for r in jsonl(ROOT / f"data/{c}-{s}.jsonl")]
    texts += [r[k] for r in gold for k in ("corrected_text", "false_text")] + [r[k] for r in primary for k in ("a_text", "b_text")] + [r["text"] for r in bases]
    return questions, texts, posts


def embedder():
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok, model = AutoTokenizer.from_pretrained(MINILM), AutoModel.from_pretrained(MINILM).eval()

    def embed(questions):
        out = []
        for i in range(0, len(questions), 128):
            enc = tok([ASK_TAG.sub("", q) for q in questions[i : i + 128]], padding=True, truncation=True, max_length=128, return_tensors="pt")
            with torch.inference_mode():
                hidden = model(**enc).last_hidden_state
            mask = enc.attention_mask[..., None]
            out.append(torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1), dim=1))
        return torch.cat(out)

    return embed


def learned_text(raw):
    """What the writer learns: the answer as posted, with its paragraphs; only HTML escapes and spare blanks are mended."""
    text = html.unescape(raw).replace("\r", "").replace("\u200b", "")
    return re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]+\n", "\n", text)).strip()


def refuse(builder, test_runs, raw, text, question, score, when):
    forum = lambda t: prompts_.NOT_AN_ANSWER.search(t) or prompts_.NOT_AN_ANSWER.search(html.unescape(t))
    return ("after 29 November 2022" if when >= CUTOFF else "score under 2" if score < 2 else
            "link, edit note, quote or Reddit talk" if forum(raw) or forum(question) else
            "names a user" if any(map(USERNAME.search, (raw, html.unescape(raw), question))) else
            "not a question of 5-40 words" if not (question.endswith("?") and 5 <= words(question) <= 40) else
            "unfinished end" if trim_to_whole_sentences(text) != text else
            "script or tokens" if not mostly_latin(text) or builder.tokens(text) > prompts_.MAX_TOKENS else
            "30 words in a row with detector training" if builder.shingles(text) & builder.trained_on else
            "15 words in a row with a step 1-2 test text" if run15(text) & test_runs else None)


def build():
    import torch

    builder = items_.Builder()
    for name in ("main-validation", "web-validation", "main-n1-train", "main-n1-validation"):
        for r in jsonl(ROOT / f"data/{name}.jsonl"):
            builder.trained_on |= builder.shingles(r["clean_text"])
    questions, texts, test_posts = earlier_tests()
    test_runs = set().union(*map(run15, texts))
    print("earlier test questions:", {k: len(v) for k, v in questions.items()}, "| texts:", len(texts), flush=True)
    posts, shp = load_posts()
    drops, rows = Counter(), []
    for community, post, q, cased, answers in posts:
        good = []
        for comment, score, raw, when in answers:
            answer = learned_text(raw)
            text = canonicalise(answer)  # every rule is applied to what the writer will see
            if not prompts_.LOW <= words(text) <= prompts_.HIGH:
                continue
            reason = refuse(builder, test_runs, raw, text, q, score, when)
            if reason:
                drops[reason] += 1
            else:
                good.append((score, comment, text, answer))
        if good:
            score, comment, text, answer = max(good)
            rows.append({"post": post, "comment": comment, "community": community, "score": score, "cased": cased, "question": q[0].upper() + q[1:],
                         "answer": answer, "text": text, "words": words(text)})
    print("answers of 150-300 words dropped:", dict(drops), "| questions left", len(rows), flush=True)
    filtered = {"5+": sum(r["score"] >= 5 for r in rows), "2-4": sum(r["score"] < 5 for r in rows)}

    embed = embedder()
    flat = [q for v in questions.values() for q in v]
    same, near = {norm(q) for q in flat}, embed(flat)
    E = embed([r["question"] for r in rows])
    R = [run15(r["text"]) for r in rows]
    top = torch.cat([(E[i : i + 2000] @ near.T).max(1).values for i in range(0, len(E), 2000)]).tolist()
    excluded, pool = Counter(), []
    for i, r in enumerate(rows):
        reason = "same Reddit post" if r["post"] in test_posts else "same question" if norm(r["question"]) in same else "similar question" if top[i] >= BETWEEN else None
        if reason:
            excluded[reason] += 1
        else:
            pool.append(i)

    def distinct(ix):
        keep = []
        for i in sorted(ix, key=lambda i: (-rows[i]["score"], order(rows[i]["post"]))):
            if not keep or float((E[keep] @ E[i]).max()) < WITHIN:
                keep.append(i)
        return keep

    def away(ix, *parts):
        """Those that share neither a close question nor 15 words in a row with an earlier part."""
        block = [i for p in parts for i in p]
        runs = set().union(*(R[i] for i in block))
        sims = (E[ix] @ E[block].T).max(1).values.tolist()
        return [i for i, s in zip(ix, sims) if s < BETWEEN and not R[i] & runs]

    by_hash = lambda ix, draw: sorted(ix, key=lambda i: order(rows[i]["post"], draw))
    high = distinct([i for i in pool if rows[i]["score"] >= 5])
    part = {"final": [i for i in by_hash(high, "final") if rows[i]["community"] == "explainlikeimfive" and rows[i]["cased"]][:FINAL]}
    rest = away([i for i in by_hash(high, "writer") if i not in set(part["final"])], part["final"])
    part["writer-validation"] = rest[:VALIDATION]
    part["writer-train"] = away(rest[VALIDATION:], part["writer-validation"])
    low = by_hash(distinct(away([i for i in pool if rows[i]["score"] < 5], *part.values())), "hardening")
    part["hard-validation"] = low[:HARD_VALIDATION]
    low = away(low[HARD_VALIDATION:], part["hard-validation"])
    part["hard-train"], part["hard-reserve"] = low[:HARD], low[HARD:]

    DATA.mkdir(exist_ok=True)
    info = {"shp_revision": shp, "after_filters": filtered, "dropped_answers": dict(drops), "dropped_questions": dict(excluded),
            "earlier_test_questions": {k: len(v) for k, v in questions.items()}, "parts": {}}
    for name in PARTS:
        chosen = [rows[i] for i in part[name]]
        body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in chosen)
        (DATA / f"{name}.jsonl").write_text(body)
        info["parts"][name] = {"questions": len(chosen), "communities": dict(Counter(r["community"] for r in chosen).most_common()), "median_words": sorted(r["words"] for r in chosen)[len(chosen) // 2],
                               "sha256": hashlib.sha256(body.encode()).hexdigest()}
    (OUT / "dataset.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info, indent=1))


def verify():
    builder = items_.Builder()
    for name in ("main-validation", "web-validation", "main-n1-train", "main-n1-validation"):
        for r in jsonl(ROOT / f"data/{name}.jsonl"):
            builder.trained_on |= builder.shingles(r["clean_text"])
    questions, texts, test_posts = earlier_tests()
    info = json.loads((OUT / "dataset.json").read_text())
    parts = {n: jsonl(DATA / f"{n}.jsonl") for n in PARTS}
    flat = [q for v in questions.values() for q in v]
    embed = embedder()
    near, test_runs, same = embed(flat), set().union(*map(run15, texts)), {norm(q) for q in flat}
    E, R = {n: embed([r["question"] for r in v]) for n, v in parts.items()}, {n: [run15(r["text"]) for r in v] for n, v in parts.items()}
    every = [r for v in parts.values() for r in v]
    source = {(c, p): (q, a) for c, p, q, _, a in load_posts()[0] if p in {r["post"] for r in every}}
    assert {n: len(parts[n]) for n in PARTS[:2] + PARTS[3:5]} == dict(zip(PARTS[:2] + PARTS[3:5], (FINAL, VALIDATION, HARD_VALIDATION, HARD)))
    assert {r["community"] for r in parts["final"]} == {"explainlikeimfive"}
    assert len({r["post"] for r in every}) == len({r["comment"] for r in every}) == len(every)
    for n, rows in parts.items():
        assert hashlib.sha256((DATA / f"{n}.jsonl").read_bytes()).hexdigest() == info["parts"][n]["sha256"]
        for r in rows:
            assert r["post"] not in test_posts and norm(r["question"]) not in same and (r["score"] < 5) == n.startswith("hard")
            assert canonicalise(r["answer"]) == r["text"] and prompts_.LOW <= r["words"] == words(r["text"]) <= prompts_.HIGH, r["comment"]
            q, answers = source[(r["community"], r["post"])]
            fine = [(s, c, learned_text(raw)) for c, s, raw, when in answers if prompts_.LOW <= words(canonicalise(learned_text(raw))) <= prompts_.HIGH
                    and refuse(builder, test_runs, raw, canonicalise(learned_text(raw)), q, s, when) is None]
            assert max((s, c) for s, c, _ in fine) == (r["score"], r["comment"]) and (r["score"], r["comment"], r["answer"]) in fine and r["question"] == q[0].upper() + q[1:], r["comment"]
        assert float((E[n] @ near.T).max()) < BETWEEN
        S = E[n] @ E[n].T
        S.fill_diagonal_(0)
        print(n, len(rows), "closest to a test question %.3f, inside %.3f" % (float((E[n] @ near.T).max()), float(S.max())))
        assert float(S.max()) < WITHIN + 1e-5
    for a, one in enumerate(PARTS):
        for two in PARTS[a + 1 :]:
            if (one, two) != ("hard-train", "hard-reserve"):
                assert float((E[one] @ E[two].T).max()) < BETWEEN + 1e-5 and not set().union(*R[one]) & set().union(*R[two]), (one, two)
    print("ALL RULES HOLD")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=("build", "verify"))
    {"build": build, "verify": verify}[parser.parse_args().what]()
