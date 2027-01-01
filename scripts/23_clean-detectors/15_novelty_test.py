#!/usr/bin/env python3
"""Is the N1 framing human-like, or only new to the detectors? No API. The originals are never replaced.

prompts  N1 writing prompts for training (new questions) and the prompts of a framing no detector has seen (N3)
data     training files of the copies: every original row, plus N1 text paired with new human windows
shape    apply the step 2 length rule to the N3 answers
score    P(AI) of every test text from one detector, original or copy
report   tables: originals against copies, on the same texts
"""

import argparse
import hashlib
import importlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT / "src"), str(Path(__file__).parent)]
from textops import end_at_next_item

prompts_ = importlib.import_module("11_step2_prompts")
ROOT, OUT, jsonl = prompts_.ROOT, PROJECT / "results/clean-detectors/novelty", prompts_.jsonl
DATA, STEP2 = ROOT / "novelty", prompts_.DATA
SEED = 20270102
HOT = prompts_.SETTINGS["t1.0"]
N3 = "Public evening talk at the town library, programme notes\n\nTonight's question: {q}\n\n"
PROMPT_WORDS = re.compile(r"reader (?:asks|writes)|correspondent (?:replies|responds|writes)|letters page|general-interest magazine", re.I)
PER_MODEL = {"train": 1500, "validation": 150}
COPIES = {"copy_qwen3": ("qwen3-variable", ROOT / "models/qwen3-main-n1"), "copy_distilbert": ("distilbert", ROOT / "models/distilbert-main-n1")}


def write(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(path.name, len(rows))


def build_prompts():
    from datasets import load_dataset

    DATA.mkdir(exist_ok=True)
    questions = json.loads((prompts_.OUT / "questions.json").read_text())["questions"]
    held_out = {" ".join(q["question"].lower().split()) for q in questions}
    excluded = json.loads((ROOT / "prompts/excluded-groups.json").read_text())
    excluded = set(excluded["pool"]) | set(excluded["reserved_step2"])
    prompts = load_dataset("rasbt/human-writing-prompts-6k")
    rng, jobs = random.Random(SEED), {"0.6b": [], "4b": []}
    for split, quota in PER_MODEL.items():
        rows = [r for s in prompts for r in prompts[s] if r["split"] == split and r["group_id"] not in excluded and " ".join(r["prompt"].lower().split()) not in held_out]
        rng.shuffle(rows)
        assert len(rows) >= 2 * quota or split == "validation", (split, len(rows))
        for m, size in enumerate(jobs):
            model, revision = prompts_.MODELS[size]
            for i in range(quota):
                r = rows[(m * quota + i) % len(rows)]
                jobs[size].append({"id": f"n1:{split}:{size}:{i}", "split": split, "size": size, "model": model, "revision": revision, "group_id": r["group_id"],
                                   "source_collection": r["source_collection"], "chat": False, "prompt": prompts_.FRAMINGS["N1"].replace("{q}", r["prompt"]),
                                   "max_new_tokens": prompts_.NEW_TOKENS, **HOT})
    for size, rows in jobs.items():
        write(DATA / f"prompts-train-{size}.jsonl", rows)
    for size, (model, revision) in prompts_.MODELS.items():
        write(DATA / f"prompts-n3-{size}.jsonl", [
            {"id": f"{size}|{q['qid']}|N3|t1.0|{a}", "qid": q["qid"], "set": q["set"], "size": size, "framing": "N3", "setting": "t1.0", "answer": a, "model": model,
             "revision": revision, "chat": False, "prompt": N3.replace("{q}", q["question"]), "max_new_tokens": prompts_.NEW_TOKENS, **HOT}
            for q in questions for a in range(prompts_.ANSWERS)])


def generated(name):
    wanted = {r["id"]: r for r in jsonl(DATA / f"prompts-{name}.jsonl")}
    rows = [r for path in DATA.glob(f"gen-{name}*.jsonl") for r in jsonl(path)]
    by_id = {r["id"]: r for r in rows}
    assert len(rows) == len(by_id) and by_id.keys() == wanted.keys(), (name, len(rows), len(wanted))
    assert all(by_id[i]["prompt"] == wanted[i]["prompt"] and by_id[i]["model"] == wanted[i]["model"] for i in wanted)
    return [by_id[i] for i in wanted]


def runs(text, size=30):
    t = text.lower().split()
    return {hash(" ".join(t[i : i + size])) for i in range(len(t) - size + 1)}


def step2_answers():
    return [r for r in jsonl(STEP2 / "answers.jsonl") if r["setting"] == "t1.0"]


def build_data():
    """The original files, unchanged, plus N1 text. Each N1 window gets the unused human window of the same source that is
    closest in length, drawn from the human texts already in that split, so the classes stay equal in number, source and length."""
    data_ = importlib.import_module("05_build_datasets")
    original = {split: jsonl(ROOT / f"data/main-{split}.jsonl") for split in PER_MODEL}
    ids = {split: {r["id"] for r in rows if r["label"] == 0} for split, rows in original.items()}
    human = [r for r in data_.load_main()[0] if r["id"] in ids.get(r["split"], ())]
    ai = [{"id": r["id"], "raw": end_at_next_item(r["text"]), "split": r["split"], "group": r["group_id"], "source": r["source_collection"],
           "generator": r["model"], "origin": f"N1_{r['size']}"} for size in ("0.6b", "4b") for r in generated(f"train-{size}")]
    rows, dropped = data_.drop_shared_passages(data_.prepare(human + ai))
    held_out = set().union(*(runs(r["text"]) for r in human_texts() + [r for r in step2_answers() if not r["thrown_out"]]))
    used = {r[k] for rows_ in original.values() for r in rows_ for k in ("text", "clean_text")}
    rng, refused = random.Random(SEED), Counter()
    windows = data_.Windows(rng)
    cells = {}
    for r in rows:
        cells.setdefault((r["split"], r["source"]), ([], []))[r["origin"] != "human"].append(r)

    def draw(members):
        out = []
        for r in members:
            text = windows.draw(r)
            reason = ("does not fit" if not text else "shares 30 words with a test text" if runs(text) & held_out else "already a training text" if text in used
                      else "has words of the prompt" if r["origin"] != "human" and PROMPT_WORDS.search(text) else None)
            if reason:
                refused[f"{'human' if r['origin'] == 'human' else 'N1'}: {reason}"] += 1
            else:
                out.append((data_.words(text), rng.random(), r, text))
        return out

    added, gaps = {split: [] for split in PER_MODEL}, []
    for (split, source), (people, machine) in sorted(cells.items()):
        number = 0
        for _ in range(4):  # an N1 text left without a partner draws again
            free, left = draw(people), []
            for n, _, a, a_text in draw(machine):
                best = min(free, key=lambda h: (abs(h[0] - n), h[1]), default=None)
                if best is None or {best[3], a_text} & used or abs(best[0] - n) > data_.TOLERANCE * max(best[0], n):
                    continue
                free.remove(best)
                left.append(a["id"])
                h, texts, crops = best[2], (best[3], a_text), []
                people = [p for p in people if p["id"] != h["id"]]
                for side in ("start", "end"):
                    if rng.random() < data_.CROP_RATE:
                        cut = data_.crop_pair(*texts, side, rng)
                        if cut and all(data_.words(t) >= data_.MIN_CROPPED for t in cut) and abs(data_.words(cut[0]) - data_.words(cut[1])) <= data_.TOLERANCE * max(map(data_.words, cut)) and not used & set(cut):
                            texts, crops = cut, crops + [side]
                used.update(texts, (best[3], a_text))
                gaps.append(data_.words(texts[0]) - data_.words(texts[1]))
                for label, (row, clean) in enumerate(((h, best[3]), (a, a_text))):
                    added[split].append({"id": row["id"] + ("#2" if not label else ""), "pair": f"n1:{split}:{source}:{number}", "label": label, "text": texts[label], "clean_text": clean,
                                         "crops": crops, "origin": row["origin"], "generator": row["generator"], "source": source, "group": row["group"], "words": data_.words(texts[label])})
                number += 1
            machine = [a for a in machine if a["id"] not in set(left)]
    info = {"n1_generated": Counter(r["split"] for r in ai), "n1_usable": Counter(r["split"] for r in rows if r["origin"] != "human"), "dropped_whole_texts": dropped, "windows_refused": refused,
            "human_minus_n1_words": {"mean": sum(gaps) / len(gaps), "largest": max(map(abs, gaps)), "human_shorter": sum(g < 0 for g in gaps), "equal": sum(g == 0 for g in gaps), "human_longer": sum(g > 0 for g in gaps)}}
    for split, old in original.items():
        new = added[split]
        assert sum(r["label"] for r in new) * 2 == len(new) and not any(runs(r["text"]) & held_out for r in new)
        write(ROOT / f"data/main-n1-{split}.jsonl", old + new)
        info[split] = {"original_rows": len(old), "added_rows": len(new), "added_origin": Counter(r["origin"] for r in new), "added_source": Counter(r["source"] for r in new if r["label"]),
                       "median_words": {k: sorted(r["words"] for r in new if r["label"] == k)[len(new) // 4] for k in (0, 1)}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dataset.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info, indent=1))


def shape_n3():
    """N3 answers under the frozen step 2 length rule."""
    score_ = importlib.import_module("12_step2_score")
    tokens = score_.token_counter()
    keep = ("id", "qid", "set", "size", "framing", "setting", "answer", "gen_tokens")
    write(DATA / "n3-answers.jsonl", [{k: r[k] for k in keep} | {"raw": r["text"]} | score_.shape(r["text"], r["hit_cap"], tokens) for size in prompts_.MODELS for r in generated(f"n3-{size}")])


def human_texts():
    """Held-out human texts of 150-300 words: step 1 windows of every source, and the step 2 references."""
    out = [{"group": r["group"], "set": "step 1, all sources", "source": r["source"], "text": r["text"]} for r in jsonl(ROOT / "report-items.jsonl")
           if r["part"] == "human" and r["form"] == "window" and r["band"] == 120 and 150 <= r["words"] <= 300]
    for r in jsonl(STEP2 / "human.jsonl"):
        out.append({"group": r["group"], "set": "step 2, " + ("reserved" if r["role"].startswith("reserved") else "ELI5"), "source": r["source"], "text": r["text"]})
    return out


def score(name):
    from ai_detector import load_classifier

    wanted = {r["text"] for r in step2_answers() + jsonl(DATA / "n3-answers.jsonl") if not r["thrown_out"]}
    wanted |= {r["text"] for r in human_texts()} | {r["clean_text"] for r in jsonl(ROOT / "data/main-test.jsonl")}
    registry, artifact = (COPIES | importlib.import_module("08_evaluate").DETECTORS)[name]
    texts = sorted(wanted, key=lambda t: (len(t), t))
    scores = load_classifier(registry, artifact_path=artifact, device="cuda").score_many(texts, batch_size=16)
    assert len(scores) == len(texts) and all(s == s for s in scores)
    weights = hashlib.sha256((artifact / "model.safetensors").read_bytes()).hexdigest()
    (DATA / f"scores-{name}.json").write_text(json.dumps({"weights_sha256": weights, "scores": dict(zip(texts, scores))}, ensure_ascii=False))
    print("DONE", name, len(texts), weights[:12])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=("prompts", "data", "shape", "score", "report"))
    parser.add_argument("--detector", choices=(*COPIES, "clean_qwen3", "clean_distilbert", "clean_roberta_web"))
    parser.add_argument("--only", choices=("Qwen3", "DistilBERT"), help="report one detector, when the other copy failed")
    args = parser.parse_args()
    if args.what == "score":
        score(args.detector)
    elif args.what == "report":
        importlib.import_module("16_novelty_report").main(args.only)
    else:
        {"prompts": build_prompts, "data": build_data, "shape": shape_n3}[args.what]()
