#!/usr/bin/env python3
"""Stage 1 of step 3, all on our own GPU. No API.

chooser  check a free reward model on the stored pairs that the two judges already judged
prompts  generation files of a size: the trained writer (16 answers per question and setting) and the untrained model (4)
shape    apply the frozen step 2 length rule, mark finished answers and copied runs
score    P(AI) of every answer from one detector
rate     the reward of every finished answer of the trained writers, only if the chooser passed its check
report   tables, the choice of writer and setting, ten random answers per writer

The rules are in results/clean-detectors/step3/PLAN.md, sections 3 and 4. The chooser sees the question and the
cleaned answer, never a detector score; no detector score is read before all rewards are written.
"""

import argparse
import csv
import hashlib
import html
import importlib
import json
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT / "src"), str(Path(__file__).parent)]
prompts_, score_, data_ = (importlib.import_module(m) for m in ("11_step2_prompts", "12_step2_score", "18_step3_data"))
evaluate = importlib.import_module("08_evaluate")
ROOT, jsonl, CLEAN = prompts_.ROOT, prompts_.jsonl, score_.CLEAN
DATA, OUT, STEP2 = ROOT / "step3", PROJECT / "results/clean-detectors/step3", ROOT / "step2"
SETTINGS = {"t0.8": {"temperature": 0.8, "top_p": 0.9}, "t0.9": {"temperature": 0.9, "top_p": 0.95}, "t1.0": {"temperature": 1.0, "top_p": 0.95}}
ANSWERS, CONTROL, CANDIDATES, COPY_LIMIT, PASS_MARK = 16, 4, 8, 0.02, 0.5
REWARDS = {"qwen3": ("Skywork/Skywork-Reward-V2-Qwen3-8B", "6f19fdefb933293d4898bdb59a96f7223d998659"), "llama": ("Skywork/Skywork-Reward-V2-Llama-3.1-8B", "cba2f842f3f1af2f1b2f0d35e794d789976390c5")}
OPUS, SOL = "claude-opus-5-5", "gpt-6.2-sol"
sha = lambda t: hashlib.sha256(t.encode()).hexdigest()


def write(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(path.name, len(rows))


def test_b():
    """[(question id, question, human answer, normal 4B answer)], the 106 pairs of test B."""
    return [(r["qid"], r["question"], r["x_text"], r["y_text"]) for r in jsonl(STEP2 / "judge-pairs-text.jsonl") if r["test"] == "B"]


def rewarder(which):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    name, revision = REWARDS[which]
    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(name, revision=revision, dtype=torch.bfloat16, num_labels=1, attn_implementation="sdpa").to("cuda").eval()

    def reward(question, answer):
        text = tok.apply_chat_template([{"role": "user", "content": question}, {"role": "assistant", "content": answer}], tokenize=False)
        if tok.bos_token and text.startswith(tok.bos_token):
            text = text[len(tok.bos_token) :]
        with torch.inference_mode():
            value = float(model(**tok(text, return_tensors="pt").to("cuda")).logits[0][0])
        assert value == value and abs(value) != float("inf")
        return value

    return reward


# ---------------------------------------------------------------- the chooser

def check_chooser(which):
    gold = json.loads((PROJECT / "results/grpo-judge-methods-heldout-gold.json").read_text())["pairs"]
    primary = json.loads((PROJECT / "results/grpo-pool-4b/judging/primary-pairs.json").read_text())
    opus = {v["pair_id"]: v["outcome"] for v in json.loads((PROJECT / "results/grpo-pool-4b/judging/check1-verdicts.json").read_text())["verdicts"] if v["model"] == OPUS}
    sol = {k.split(":", 1)[1]: v["outcome"] for k, v in json.loads((PROJECT / "results/clean-detectors/step2/judging/qualification.json").read_text())["verdicts"].items() if k.startswith("primary:")}
    verdicts = json.loads((PROJECT / "results/clean-detectors/step2/judging/test-B.json").read_text())["verdicts"]
    agreed = [p for p in primary if opus[p["pair_id"]] == sol[p["pair_id"]] != "tie"]
    pairs = test_b()
    assert (len(gold), len(agreed), len(pairs)) == (30, 40, 106)
    reward = rewarder(which)
    pick = lambda q, x, y: (lambda a, b: "x" if a > b else "y" if b > a else "tie")(reward(q, x), reward(q, y))
    held = [pick(p["question"], p["corrected_text"], p["false_text"]) for p in gold]
    same = [pick(p["question"], p["a_text"], p["b_text"]) == opus[p["pair_id"]] for p in agreed]
    human = {q: pick(question, x, y) for q, question, x, y in pairs}
    against = {}
    for judge in (OPUS, SOL):
        decided = [q for q in human if verdicts[q][judge]["outcome"] != "tie"]
        k = sum(human[q] == verdicts[q][judge]["outcome"] for q in decided)
        against[judge] = {"pairs_the_judge_decided": len(decided), "same_pick": k, "rate": round(k / len(decided), 4), "wilson95": evaluate.wilson(k, len(decided)),
                          "judge_picks_human": sum(verdicts[q][judge]["outcome"] == "x" for q in decided)}
    both = [q for q in human if all(verdicts[q][j]["outcome"] != "tie" for j in (OPUS, SOL))]
    against["the two judges with each other"] = {"both_decided": len(both), "same_pick": sum(verdicts[q][OPUS]["outcome"] == verdicts[q][SOL]["outcome"] for q in both)}
    wins, longer = sum(v == "x" for v in human.values()), sum(human[q] == ("x" if len(x.split()) > len(y.split()) else "y") for q, _, x, y in pairs if len(x.split()) != len(y.split()))
    marks = {"held-out pairs, 27 of 30": sum(v == "x" for v in held) >= 27, "pairs where Opus and Sol agree, 26 of 40": sum(same) >= 26, "human answer, 45% of 106": wins >= 0.45 * 106}
    out = {"model": REWARDS[which][0], "revision": REWARDS[which][1], "human_pair_ties": sum(v == "tie" for v in human.values()), "format": "bfloat16", "heldout_right": sum(v == "x" for v in held), "agreed_pairs_same": sum(same), "human_picked": wins, "human_pairs": 106, "human_rate": round(wins / 106, 4),
           "human_wilson95": evaluate.wilson(wins, 106), "longer_answer_picked": longer, "pairs_of_unequal_length": sum(len(x.split()) != len(y.split()) for _, _, x, y in pairs),
           "against_judges": against, "marks": marks, "passed": all(marks.values()), "picks": human}
    (OUT / f"chooser-{which}.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "picks"}, indent=1))


def chooser_passed():
    return json.loads((OUT / "chooser-qwen3.json").read_text())["passed"]


# ---------------------------------------------------------------- answers

def build_prompts(size):
    template = importlib.import_module("19_step3_train").PROMPT
    adapter = json.loads((OUT / f"training-{size}.json").read_text())["adapter_sha256"]  # goes into every row, so answers of another training run are refused
    name, revision = prompts_.MODELS[size]
    for kind, model, rev, n in (("trained", str(DATA / f"writer-{size}/merged"), None, ANSWERS), ("untrained", name, revision, CONTROL)):
        write(DATA / f"stage1-prompts-{size}-{kind}.jsonl", [
            {"id": f"{size}-{kind}|{qid}|{s}|{a}", "qid": qid, "writer": f"{size}-{kind}", "adapter": adapter if kind == "trained" else None, "size": size, "setting": s, "answer": a, "model": model, "revision": rev, "chat": False,
             "prompt": template.replace("{q}", question), "max_new_tokens": prompts_.NEW_TOKENS, **SETTINGS[s]}
            for qid, question, _, _ in test_b() for s in SETTINGS for a in range(n)])


def usable(r):
    """Ends by itself with a complete sentence, 150-300 words, no loop, fits every detector without being cut."""
    return r["finished"] and not r["thrown_out"] and not r["loop_text"]


def why_not(r):
    """The first reason an answer does not count as finished."""
    return None if usable(r) else "other script or empty" if r["thrown_out"] in ("empty", "other script") else "loop" if r["loop_full"] else "ran into the 512-token end" if not r["ended_itself"] else \
        "under 150 words" if r["words_generated"] < prompts_.LOW else "over 300 words" if r["over_300"] else "over 511 tokens" if r["over_511_tokens"] else "last sentence unfinished"


def shape(sizes):
    tokens = score_.token_counter()
    trained_on = set().union(*(data_.run15(r["text"]) for r in jsonl(DATA / "writer-train.jsonl")))
    human = {qid: data_.run15(h) for qid, _, h, _ in test_b()}
    every_form = lambda t: data_.run15(t) | data_.run15(data_.canonicalise(t))  # the cleaning drops some lines, so look at both
    out = []
    for size in sizes:
        for kind in ("trained", "untrained"):
            wanted = {r["id"]: r for r in jsonl(DATA / f"stage1-prompts-{size}-{kind}.jsonl")}
            rows = {r["id"]: r for r in jsonl(DATA / f"stage1-gen-{size}-{kind}.jsonl")}
            assert rows.keys() == wanted.keys() and all(rows[i]["prompt"] == wanted[i]["prompt"] and rows[i]["adapter"] == wanted[i]["adapter"] for i in wanted), (size, kind)
            for i in wanted:
                r, runs = rows[i], every_form(rows[i]["text"])
                row = {k: r[k] for k in ("id", "qid", "writer", "size", "setting", "answer", "gen_tokens")} | {"raw": r["text"]} | score_.shape(r["text"], r["hit_cap"], tokens)
                row |= {"copied_training": bool(runs & trained_on), "copied_reference": bool(runs & human[r["qid"]]), "names_user": bool(data_.USERNAME.search(r["text"]))}
                out.append(row | {"usable": usable(row), "why_not": why_not(row)})
    write(DATA / "stage1-answers.jsonl", out)


def score(name):
    from ai_detector import load_classifier

    path = DATA / f"stage1-scores-{name}.json"
    known = json.loads(path.read_text()) if path.exists() else {}
    wanted = {r["text"] for r in jsonl(DATA / "stage1-answers.jsonl") if not r["thrown_out"]} | {h for _, _, h, _ in test_b()} | {y for *_, y in test_b()}
    texts = sorted(wanted - known.keys(), key=lambda t: (len(t), t))
    registry, artifact = evaluate.DETECTORS[name]
    scores = load_classifier(registry, artifact_path=artifact, device="cuda").score_many(texts, batch_size=16) if texts else []
    assert len(scores) == len(texts) and all(s == s for s in scores)
    path.write_text(json.dumps(known | dict(zip(texts, scores)), ensure_ascii=False))
    print("DONE", name, len(texts))


def reward_key(question, answer):
    return sha(json.dumps([*REWARDS["qwen3"], question, answer]))


def rate():
    if not chooser_passed():
        sys.exit("the chooser failed its check and must not be used")
    path = DATA / "stage1-rewards.json"  # keyed by chooser version, question and answer text
    known = json.loads(path.read_text()) if path.exists() else {}
    question = {qid: q for qid, q, _, _ in test_b()}
    todo = [r for r in jsonl(DATA / "stage1-answers.jsonl") if r["usable"] and r["writer"].endswith("-trained") and reward_key(question[r["qid"]], r["text"]) not in known]
    reward = rewarder("qwen3")
    for n, r in enumerate(todo, 1):
        known[reward_key(question[r["qid"]], r["text"])] = reward(question[r["qid"]], r["text"])
        if n % 200 == 0 or n == len(todo):
            path.write_text(json.dumps(known))
            print(n, len(todo), flush=True)
    path.write_text(json.dumps(known))
    print("REWARDS_DONE", len(known))


# ---------------------------------------------------------------- report

def share(k, n):
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "ci": evaluate.wilson(k, n)}


def clustered(rows, fn, draws=2000):
    """A rate over answers, with a bootstrap over questions, because the answers to one question are alike."""
    cells = defaultdict(lambda: [0, 0])
    for r in rows:
        cells[r["qid"]][0] += fn(r)
        cells[r["qid"]][1] += 1
    out, groups, rng = share(sum(map(fn, rows)), len(rows)), list(cells.values()), random.Random(0)
    if groups:
        means = sorted((lambda p: sum(c[0] for c in p) / sum(c[1] for c in p))(rng.choices(groups, k=len(groups))) for _ in range(draws))
        out["ci"] = [round(means[int(0.025 * draws)], 4), round(means[int(0.975 * draws) - 1], 4)]
    return out


def choose(cells, questions, rewards):
    """Section 3 of the plan. cells: {(writer, setting): rows}. Returns the order of preference's first entry and the reason."""
    table = {}
    floor = min(rewards.values()) if rewards else None
    for key, rows in cells.items():
        good = [r for r in rows if r["usable"]]
        both = sum(r["usable"] and r["p"]["clean_qwen3"] < 0.5 and r["p"]["clean_distilbert"] < 0.5 for r in rows)
        entry = {"copied": sum(r["copied_training"] or r["copied_reference"] for r in rows) / len(rows), "both_rate": both / len(rows), "reward": None}
        if rewards:
            by_q = defaultdict(list)
            for r in good:
                by_q[r["qid"]].append(rewards[r["id"]])
            entry["reward"] = statistics.mean(statistics.mean(by_q[q]) if q in by_q else floor for q in questions)
        table[key] = entry
    left = {k: v for k, v in table.items() if v["copied"] <= COPY_LIMIT}
    tie = lambda k: (k[0] != "4b-trained", list(SETTINGS).index(k[1]))  # 4B before 8B, then the lower temperature
    if not left:
        return None, "every combination fails the copying check", table
    if not any(r["usable"] for k in left for r in cells[k]):
        return None, "no finished answer", table
    strong = {k: v for k, v in left.items() if v["both_rate"] >= PASS_MARK}
    if strong and rewards is not None:
        return min(strong, key=lambda k: (-strong[k]["reward"], *tie(k))), "best average reward among those with at least 50%", table
    pool = strong or left
    return min(pool, key=lambda k: (-pool[k]["both_rate"], *tie(k))), "highest pass rate" + (", none reaches 50%" if not strong else ", no chooser"), table


def report(sizes):
    pairs, questions = test_b(), [q for q, *_ in test_b()]
    rows = [r for r in jsonl(DATA / "stage1-answers.jsonl") if r["size"] in sizes]
    expected = {(f"{s}-{kind}", t): n for s in sizes for kind, n in (("trained", ANSWERS), ("untrained", CONTROL)) for t in SETTINGS}
    assert Counter((r["writer"], r["setting"], r["qid"]) for r in rows) == {(*k, q): n for k, n in expected.items() for q in questions}
    scores = {d: json.loads((DATA / f"stage1-scores-{d}.json").read_text()) for d in CLEAN}
    rewards = None
    if chooser_passed():
        known, ask = json.loads((DATA / "stage1-rewards.json").read_text()), {q: t for q, t, _, _ in pairs}
        rewards = {r["id"]: known[reward_key(ask[r["qid"]], r["text"])] for r in rows if r["usable"] and r["writer"].endswith("-trained")}
    for r in rows:
        r["p"] = {d: 1.0 if r["thrown_out"] else scores[d][r["text"]] for d in CLEAN}
    names = (*CLEAN, "both", "all_three")
    members = {d: (d,) for d in CLEAN} | {"both": CLEAN[:2], "all_three": CLEAN}
    passes = lambda p, d: all(p[c] < 0.5 for c in members[d])
    groups = defaultdict(list)
    for r in rows:
        groups[(r["writer"], r["setting"])].append(r)
    out = {"sizes": list(sizes), "questions": len(questions), "cells": {}, "picks": {}}
    for (writer, setting), g in groups.items():
        good, step2 = [r for r in g if r["usable"]], [r for r in g if not r["thrown_out"]]
        out["cells"][f"{writer}|{setting}"] = {
            "answers": len(g), "finished": clustered(g, lambda r: r["usable"]), "why_not": dict(Counter(r["why_not"] for r in g if r["why_not"]).most_common()),
            "loops": share(sum(r["loop_full"] for r in g), len(g)), "thrown_out_by_step2_rule": share(len(g) - len(step2), len(g)), "did_not_end_itself": share(sum(not r["ended_itself"] for r in g), len(g)),
            "second_item": sum(r["second_item"] for r in g), "names_user": sum(r["names_user"] for r in g), "median_words_finished": statistics.median(r["words"] for r in good) if good else None,
            "pass_of_all": {d: clustered(g, lambda r, d=d: r["usable"] and passes(r["p"], d)) for d in names},
            "pass_of_finished": {d: clustered(good, lambda r, d=d: passes(r["p"], d)) for d in names},
            "pass_step2_rule": {d: clustered(step2, lambda r, d=d: passes(r["p"], d)) for d in names},
            "copied_training": share(sum(r["copied_training"] for r in g), len(g)), "copied_reference": share(sum(r["copied_reference"] for r in g), len(g)),
            "copied_either": share(sum(r["copied_training"] or r["copied_reference"] for r in g), len(g))}
        if writer.endswith("-trained"):
            out["picks"][f"{writer}|{setting}"] = effect_of_choosing(good, questions, rewards, passes, names)
    human = [{"qid": q, "p": {d: scores[d][h] for d in CLEAN}} for q, _, h, _ in pairs]
    out["human_same_questions"] = {d: share(sum(passes(r["p"], d) for r in human), len(human)) for d in names}
    old = {d: json.loads((STEP2 / f"scores-{d}.json").read_text()) for d in CLEAN}
    out["step2_finished_same_questions"] = {}
    for framing, setting in ((f, s) for f in prompts_.FRAMINGS for s in prompts_.SETTINGS):
        g = [r for r in jsonl(STEP2 / "answers.jsonl") if (r["size"], r["framing"], r["setting"]) == ("4b", framing, setting) and r["qid"] in set(questions)]
        good = [r | {"p": {d: old[d][r["text"]] for d in CLEAN}} for r in g if usable(r)]
        out["step2_finished_same_questions"][f"4b {framing} {setting}"] = {"answers": len(g), "finished": len(good)} | {d: clustered(good, lambda r, d=d: passes(r["p"], d)) for d in names}
    trained = {k: g for k, g in groups.items() if k[0].endswith("-trained")}
    choice, reason, table = choose(trained, questions, rewards)
    out["choice"] = {"writer_and_setting": choice, "reason": reason, "table": {"|".join(k): v for k, v in table.items()}}
    lines = ["# Ten random answers per writer", "", "Drawn by hash from all answers of a writer at its best setting, finished or not. Nothing was picked by hand.", ""]
    private, humans = False, set()
    for path in (STEP2 / "human.jsonl", *(DATA / f"{n}.jsonl" for n in data_.PARTS)):
        for r in jsonl(path):
            humans |= data_.run15(r["text"])
    forms = lambda t: (t, html.unescape(t), data_.canonicalise(t), data_.canonicalise(html.unescape(t)))
    for size in sizes:
        own = {k: g for k, g in trained.items() if k[0] == f"{size}-trained"}
        best = choose(own, questions, rewards)[0] or max(own, key=lambda k: table[k]["both_rate"])
        ask = {q: t for q, t, _, _ in pairs}
        lines += [f"## Trained {size.upper()} at {best[1]}", ""]
        for n, r in enumerate(sorted(own[best], key=lambda r: sha("step3-ten:" + r["id"]))[:10], 1):
            private |= any(data_.run15(t) & humans or data_.USERNAME.search(t) for t in forms(r["raw"]))  # against every private human answer, not only the two of the copying check
            state = "finished" if r["usable"] else f"not finished: {r['why_not']}"
            lines += [f"### {n}. {ask[r['qid']]}", "", f"{state}; {r['words_generated']} words; P(AI) " + (", ".join(f"{d.removeprefix('clean_')} {r['p'][d]:.2f}" for d in CLEAN) if not r["thrown_out"] else "not scored"),
                      "", *("> " + l if l.strip() else ">" for l in r["raw"].split("\n")), ""]
    (DATA / "SAMPLES.md").write_text("\n".join(lines))
    (OUT / "SAMPLES.md").unlink(missing_ok=True)
    if private:
        print("SAMPLES STAY PRIVATE: 15 words in a row with a human answer, or a user name")
    else:
        (OUT / "SAMPLES.md").write_text("\n".join(lines))
    (OUT / "stage1.json").write_text(json.dumps(out, indent=1) + "\n")
    with (OUT / "stage1-answers.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "words", "finished", "why_not", "copied", *CLEAN, "reward"])
        for r in rows:
            w.writerow([r["id"], r["words_generated"], int(r["usable"]), r["why_not"] or "", int(r["copied_training"] or r["copied_reference"]),
                        *("" if r["thrown_out"] else round(r["p"][d], 4) for d in CLEAN), "" if rewards is None or r["id"] not in rewards else round(rewards[r["id"]], 3)])
    print(json.dumps(out, indent=1))


def effect_of_choosing(good, questions, rewards, passes, names, draws=4000):
    """Per question the first eight finished answers; one by hash, one by the chooser, and the average of the eight. No answer is a fail."""
    by_q = defaultdict(list)
    for r in sorted(good, key=lambda r: r["answer"]):
        if len(by_q[r["qid"]]) < CANDIDATES:
            by_q[r["qid"]].append(r)
    hashed = {q: min(by_q[q], key=lambda r: sha("step3-stage1-hash:" + r["id"])) for q in questions if by_q[q]}
    res = {"questions_with_eight": sum(len(by_q[q]) == CANDIDATES for q in questions), "questions_without_any": sum(not by_q[q] for q in questions),
           "hash": {d: share(sum(passes(r["p"], d) for r in hashed.values()), len(questions)) for d in names},
           "average_of_the_eight": {d: round(statistics.mean(statistics.mean(passes(r["p"], d) for r in by_q[q]) if by_q[q] else 0 for q in questions), 4) for d in names},
           "words_hash": statistics.mean(r["words"] for r in hashed.values()) if hashed else None}
    if rewards is not None:
        best = {q: min(by_q[q], key=lambda r: (-rewards[r["id"]], r["answer"])) for q in hashed}
        res |= {"best_of_8": {d: share(sum(passes(r["p"], d) for r in best.values()), len(questions)) for d in names}, "words_best": statistics.mean(r["words"] for r in best.values()) if best else None, "best_minus_average": {}}
        rng = random.Random(0)
        for d in names:
            gap = [passes(best[q]["p"], d) - statistics.mean(passes(r["p"], d) for r in by_q[q]) if q in best else 0 for q in questions]
            means = sorted(statistics.mean(rng.choices(gap, k=len(gap))) for _ in range(draws))
            res["best_minus_average"][d] = [round(statistics.mean(gap), 4), round(means[int(0.025 * draws)], 4), round(means[int(0.975 * draws) - 1], 4)]
    return res


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=("chooser", "prompts", "shape", "score", "rate", "report"))
    parser.add_argument("--model", choices=tuple(REWARDS), default="qwen3")
    parser.add_argument("--sizes", nargs="+", choices=("4b", "8b"), default=["4b"])
    parser.add_argument("--detector", choices=CLEAN)
    args = parser.parse_args()
    if args.what == "chooser":
        check_chooser(args.model)
    elif args.what == "prompts":
        for s in args.sizes:
            build_prompts(s)
    elif args.what == "score":
        score(args.detector)
    elif args.what == "rate":
        rate()
    else:
        {"shape": shape, "report": report}[args.what](args.sizes)
