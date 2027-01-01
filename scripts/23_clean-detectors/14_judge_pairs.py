#!/usr/bin/env python3
"""Pairs for the step 2 judge tests. No judge call is made here.

prompts  more N1 prompts for the questions of test B, so that test A finds finished answers
pairs    build both tests; no detector score is read until every pair is chosen

Test B: the human ELI5 answer (x) against a 4B answer to the same question (y: current prompt,
temperature 0.8). Both complete, word counts within 20% of the longer one, one pair per question:
the smallest word difference, then the lowest answer number.

Test A: a 4B N1 answer at temperature 1.0 (x) against the SAME y as in test B. An N1 answer ends
where a new letter or question starts after a complete sentence. Of all complete N1 answers of a
question whose word count is within 20% of y, the one with the smallest hash is taken.

The judged text is the cleaned text a detector scores. The public file holds ids, word counts and
hashes; the texts stay in the data folder. The file order is the run order: test B first, and a fixed
random order of the questions, the same in both tests.
"""

import argparse
import hashlib
import importlib
import json
import sys
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT / "src"), str(Path(__file__).parent)]
from textops import end_at_next_item

prompts_ = importlib.import_module("11_step2_prompts")
DATA, jsonl = prompts_.DATA, prompts_.jsonl
OUT = prompts_.OUT / "judging"
TEXTS = DATA / "judge-pairs-text.jsonl"
SIZE, TOLERANCE, EXTRA = "4b", 0.2, 60
DETECTORS = ("clean_qwen3", "clean_distilbert", "clean_roberta_web")


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def close(a, b):
    return abs(a - b) <= TOLERANCE * max(a, b)


def test_b():
    """[(question, human, normal answer)] for the ELI5 questions that have a match."""
    questions = [q for q in json.loads((prompts_.OUT / "questions.json").read_text())["questions"] if q["set"] == "eli5"]
    human = {h["id"]: h for h in jsonl(DATA / "human.jsonl") if h["role"] == "eli5_answer"}
    normal = {}
    for a in jsonl(DATA / "answers.jsonl"):
        if (a["size"], a["framing"], a["setting"]) == (SIZE, "current", "t0.8") and a["finished"] and not a["thrown_out"]:
            normal.setdefault(a["qid"], []).append(a)
    out = []
    for q in questions:
        h = human[q["qid"]]
        assert sha(h["text"]) == q["human_sha256"]
        found = [a for a in normal.get(q["qid"], []) if close(a["words"], h["words"])]
        if found:
            out.append((q, h, min(found, key=lambda a: (abs(a["words"] - h["words"]), a["answer"]))))
    return sorted(out, key=lambda row: sha("step2-judge-order:" + row[0]["qid"]))


def build_prompts():
    model, revision = prompts_.MODELS[SIZE]
    rows = [{"id": f"{SIZE}|{q['qid']}|N1|t1.0|{a}", "qid": q["qid"], "set": "eli5", "size": SIZE, "framing": "N1", "setting": "t1.0", "answer": a, "model": model,
             "revision": revision, "chat": False, "prompt": prompts_.FRAMINGS["N1"].replace("{q}", q["question"]), "max_new_tokens": prompts_.NEW_TOKENS, **prompts_.SETTINGS["t1.0"]}
            for q, _, _ in test_b() for a in range(prompts_.ANSWERS, prompts_.ANSWERS + EXTRA)]
    (DATA / "judge-prompts-n1.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(len(rows))


def n1_answers(wanted):
    score_ = importlib.import_module("12_step2_score")
    tokens = score_.token_counter()
    prompts = {r["id"] for r in jsonl(DATA / "judge-prompts-n1.jsonl")}
    extra = [r for path in DATA.glob("judge-gen-n1*.jsonl") for r in jsonl(path)]
    assert {r["id"] for r in extra} == prompts and len(extra) == len(prompts), (len(extra), len(prompts))
    first = [r | {"text": r["raw"], "hit_cap": not r["ended_itself"]} for r in jsonl(DATA / "answers.jsonl")
             if (r["size"], r["framing"], r["setting"]) == (SIZE, "N1", "t1.0") and r["qid"] in wanted]
    out = {}
    for r in first + extra:
        raw = end_at_next_item(r["text"])
        ended = raw != r["text"]
        shaped = score_.shape(raw, r["hit_cap"] and not ended, tokens)
        out.setdefault(r["qid"], []).append({"id": r["id"], "ended_at_next_item": ended} | shaped)
    return out


def build_pairs():
    chosen = test_b()
    n1 = n1_answers({q["qid"] for q, _, _ in chosen})
    jobs, funnel = [("B", q, h, y) for q, h, y in chosen], Counter()
    for q, _, y in chosen:
        complete = [a for a in n1[q["qid"]] if a["finished"] and not a["thrown_out"]]
        matched = [a for a in complete if close(a["words"], y["words"])]
        funnel.update(answers=len(n1[q["qid"]]), complete=len(complete), complete_and_matched=len(matched), questions_without_a_match=not matched)
        if matched:
            jobs.append(("A", q, min(matched, key=lambda a: sha("step2-test-a:" + a["id"])), y))
    texts = sorted({a["text"] for job in jobs for a in job[2:]}, key=len)
    evaluate = importlib.import_module("08_evaluate")
    from ai_detector import load_classifier

    passes = dict.fromkeys(texts, True)
    for name in DETECTORS:
        registry, artifact = evaluate.DETECTORS[name]
        for text, p in zip(texts, load_classifier(registry, artifact_path=artifact, device="cuda").score_many(texts, batch_size=16)):
            passes[text] &= p < 0.5

    def side(a):
        return {"id": a["id"], "words": a["words"], "sha256": sha(a["text"]), "passes_all_three": passes[a["text"]]} | {
            k: a[k] for k in ("loop_text", "ended_at_next_item") if k in a}

    OUT.mkdir(parents=True, exist_ok=True)
    public = [{"test": t, "qid": q["qid"], "x": side(x), "y": side(y)} for t, q, x, y in jobs]
    (OUT / "pairs.json").write_text(json.dumps(public, indent=1) + "\n")
    TEXTS.write_text("".join(json.dumps({"test": t, "qid": q["qid"], "question": q["question"], "x_text": x["text"], "y_text": y["text"]}, ensure_ascii=False) + "\n" for t, q, x, y in jobs))
    print("N1 answers:", dict(funnel))
    for t in "BA":
        part = [p for p in public if p["test"] == t]
        diff = [p["x"]["words"] - p["y"]["words"] for p in part]
        mean = lambda s: sum(p[s]["words"] for p in part) / len(part)
        print(f"Test {t}: {len(part)} pairs; x longer/equal/shorter {sum(d > 0 for d in diff)}/{sum(d == 0 for d in diff)}/{sum(d < 0 for d in diff)}; "
              f"mean words {mean('x'):.0f} and {mean('y'):.0f}; pass all three x {sum(p['x']['passes_all_three'] for p in part)}, y {sum(p['y']['passes_all_three'] for p in part)}; "
              f"loops x {sum(p['x'].get('loop_text', False) for p in part)}, y {sum(p['y'].get('loop_text', False) for p in part)}; x ended at a new item {sum(p['x'].get('ended_at_next_item', False) for p in part)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=("prompts", "pairs"))
    {"prompts": build_prompts, "pairs": build_pairs}[parser.parse_args().what]()
