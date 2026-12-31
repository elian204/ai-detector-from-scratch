#!/usr/bin/env python3
"""Step 2 tables. Runs on a CPU.

step1-settings  the free check: step 1 base-model pass rates split by sampling setting
report          every step 2 table, and the ten random answers per model

A text passes a detector when P(AI) < 0.5. Every interval for generated text is a bootstrap over questions.
"""

import argparse
import csv
import gzip
import importlib
import io
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT / "src"), str(Path(__file__).parent)]
score_ = importlib.import_module("12_step2_score")
prompts_ = importlib.import_module("11_step2_prompts")
evaluate = importlib.import_module("08_evaluate")
from textops import canonicalise

ROOT, DATA, OUT, BINS, SEED, jsonl = prompts_.ROOT, prompts_.DATA, prompts_.OUT, prompts_.BINS, prompts_.SEED, prompts_.jsonl
CLEAN = score_.CLEAN
COLUMNS = CLEAN + ("all_three",)
NAMES = {"clean_qwen3": "Qwen3", "clean_distilbert": "DistilBERT", "clean_roberta_web": "RoBERTa", "all_three": "all three", "two_selectors": "Qwen3 and DistilBERT"}
SIZES, FRAMINGS, SETTINGS, SETS = prompts_.included_models(), list(prompts_.FRAMINGS), list(prompts_.SETTINGS), ("reserved", "eli5")
DRAWS = 4000


def verdicts(p):
    v = {d: p[d] < 0.5 for d in CLEAN}
    return v | {"all_three": all(v.values()), "two_selectors": v["clean_qwen3"] and v["clean_distilbert"]}


def boot(num, den, strata=None):
    """Ratio of sums with a 95% interval from resampling whole units (within strata, if given). num and den are per unit."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    n, k, m = len(num), num.sum(), den.sum()
    if not m:
        return {"k": 0, "n": 0, "rate": None, "ci": [None, None]}
    rng, strata = np.random.default_rng(0), np.asarray(strata if strata is not None else [0] * n)
    pick = np.concatenate([rng.choice(np.flatnonzero(strata == s), (DRAWS, (strata == s).sum())) for s in np.unique(strata)], axis=1)
    top, bottom = num[pick].sum(1), den[pick].sum(1)
    lo, hi = np.percentile(top[bottom > 0] / bottom[bottom > 0], [2.5, 97.5])
    if k in (0, m):  # resampling cannot move 0% or 100%: exact bound on units, widened because units differ in size
        u, size = 1 - 0.025 ** (1 / (den > 0).sum()), den.max() / den[den > 0].min()
        bound = size * u / (1 + (size - 1) * u)
        lo, hi = (0, bound) if k == 0 else (1 - bound, 1)
    return {"k": float(k), "n": float(m), "rate": round(k / m, 4), "ci": [round(float(lo), 4), round(float(hi), 4)]}


def by_question(rows, value, base=lambda r: True):
    num, den = defaultdict(float), defaultdict(float)
    for r in rows:
        num[r["qid"]] += bool(base(r) and value(r))
        den[r["qid"]] += bool(base(r))
    keys = sorted(den)
    return boot([num[k] for k in keys], [den[k] for k in keys], [k.split(":")[0] if k.startswith(("reserved:", "eli5:")) else "" for k in keys])


def human_rates(human, column):
    """Documents x length bins: the pass rate of each document in each bin, NaN where it has no passage."""
    docs = defaultdict(lambda: [[] for _ in BINS])
    for r in human:
        docs[r["group"]][next(i for i, b in enumerate(BINS) if b[0] <= r["words"] <= b[1])].append(r["pass"][column])
    return np.array([[np.mean(v) if v else np.nan for v in docs[g]] for g in sorted(docs)])


def human_matched(rates, rows):
    """The human rate at the length mix of these answers. Within a length bin every document counts once."""
    share = np.array([sum(b[0] <= r["words"] <= b[1] for r in rows) for b in BINS], float)
    if not share.sum():
        return {"rate": None, "ci": [None, None]}
    share /= share.sum()
    pick = np.random.default_rng(0).integers(0, len(rates), (1000, len(rates)))
    draws = (np.nanmean(rates[pick], axis=1) * share).sum(1)
    return {"rate": float((np.nanmean(rates, axis=0) * share).sum()), "ci": [float(x) for x in np.percentile(draws, [2.5, 97.5])]}


pct = lambda x: "-" if x is None else f"{100 * x:.1f}%"
cell = lambda c: "-" if c["rate"] is None else f"{100 * (c['k'] / c['n'] if 'k' in c else c['rate']):.1f}% ({100 * c['ci'][0]:.0f}-{100 * c['ci'][1]:.0f})"


def table(title, head, body):
    return [f"### {title}", "", "| " + " | ".join(head) + " |", "|" + "|".join(["---"] * 2 + ["---:"] * (len(head) - 2)) + "|",
            *("| " + " | ".join(map(str, row)) + " |" for row in body), ""]


def step1_settings():
    temperature = {}
    for size in ("0.6b", "4b"):
        for path in (ROOT / "gen").glob(f"*-{size}*.jsonl"):
            for r in jsonl(path):
                assert (r["temperature"], r["top_p"]) in ((0.8, 0.9), (1.0, 0.95))
                assert temperature.setdefault((path.stem.split("-")[0], size, r["id"]), r["temperature"]) == r["temperature"]
    scores = {d: json.loads((ROOT / f"report-scores-{d}.json").read_text()) for d in CLEAN}
    rows = []
    for r in jsonl(ROOT / "report-items.jsonl"):
        if r.get("model") not in ("0.6b", "4b") or not (r["part"] == "step2_shape" or r["part"] == "ai" and r["form"] == "window" and r["band"] == 120):
            continue
        rows.append(r | {"qid": r["group"], "temperature": temperature[(r["corpus"], r["model"], r["id"].split(":", 2)[2])], "pass": verdicts({d: scores[d][r["text"]] for d in CLEAN})})
    result, lines = {}, ["# Step 1 base-model text by sampling setting", "",
                         "No new text. Share called human, with a 95% interval over source groups. Generated by `scripts/23_clean-detectors/13_step2_tables.py step1-settings`.", ""]
    for part, title in (("step2_shape", "Whole answers from their real start, 150-300 words"), ("ai", "Windows from the inside, 120-300 words")):
        body = []
        for size in ("0.6b", "4b"):
            for kind in ("doc", "qa"):
                for t in (0.8, 1.0):
                    these = [r for r in rows if (r["part"], r["model"], r["kind"], r["temperature"]) == (part, size, kind, t)]
                    res = {c: by_question(these, lambda r, c=c: r["pass"][c]) for c in COLUMNS}
                    result[f"{part}|{size}|{kind}|{t}"] = res
                    body.append([f"{size} {'document' if kind == 'doc' else 'question'}", "0.8 / 0.9" if t == 0.8 else "1.0 / 0.95", len(these), *(cell(res[c]) for c in COLUMNS)])
        lines += table(title, ["model and prompt type", "temperature / top-p", "texts", *(NAMES[c] for c in COLUMNS)], body)
    assert sum(int(v["all_three"]["n"]) for v in result.values()) == len(rows)
    (OUT / "step1-by-setting.json").write_text(json.dumps(result, indent=1) + "\n")
    (OUT / "STEP1-BY-SETTING.md").write_text("\n".join(lines))
    print("\n".join(lines))


def report():
    scores = {d: json.loads((DATA / f"scores-{d}.json").read_text()) for d in CLEAN}
    rows, human = jsonl(DATA / "answers.jsonl"), jsonl(DATA / "human.jsonl")
    for r in rows + human:
        if r.get("thrown_out"):
            r["pass"] = dict.fromkeys(COLUMNS + ("two_selectors",), False)  # counts as a fail
        else:
            r["p"] = {d: scores[d][r["text"]] for d in CLEAN}
            r["pass"] = verdicts(r["p"])
    kept = lambda r: not r["thrown_out"]
    people = {"reserved": [r for r in human if r["role"] == "reserved_reference"], "eli5": [r for r in human if r["role"].startswith("eli5")]}
    rates = {s: {c: human_rates(people[s], c) for c in COLUMNS} for s in SETS}
    result, lines = {"cells": {}, "human": {}, "best": {}}, ["# Step 2 tables", "", "Generated by `scripts/23_clean-detectors/13_step2_tables.py report`. The reading is in README.md.", "",
                     "Intervals are 95% intervals over questions (over source documents for human text). 'Human, same lengths' is the human rate at the length mix of the kept answers in that row.", ""]
    body = []
    for s in SETS:
        for b in BINS + (("all", "all"),):
            res = {}
            for c in COLUMNS:
                if b in BINS:
                    values = rates[s][c][:, BINS.index(b)]
                    values = values[~np.isnan(values)]
                else:
                    docs = defaultdict(list)
                    for r in people[s]:
                        docs[r["group"]].append(r["pass"][c])
                    values = [np.mean(docs[g]) for g in sorted(docs)]
                res[c] = boot(values, np.ones(len(values)))
            result["human"][f"{s}|{b[0]}"] = res
            body.append([s, "all" if b[0] == "all" else f"{b[0]}-{b[1]}", int(res["all_three"]["n"]), *(cell(res[c]) for c in COLUMNS)])
    own = [r for r in people["eli5"] if r["role"] == "eli5_answer"]
    result["human"]["eli5_answers_to_the_200"] = {c: boot([r["pass"][c] for r in own], np.ones(len(own))) for c in COLUMNS}
    body.append(["eli5, the answers to the 200 questions", "all", len(own), *(cell(v) for v in result["human"]["eli5_answers_to_the_200"].values())])
    lines += table("Human text called human", ["set", "words", "source documents", *(NAMES[c] for c in COLUMNS)], body)

    def describe(these, s):
        out = {"answers": len(these), "kept": by_question(these, kept), "of_kept": {}, "of_all": {}, "human": {}}
        for c in COLUMNS + ("two_selectors",):
            out["of_kept"][c] = by_question(these, lambda r: r["pass"][c], kept)
            out["of_all"][c] = by_question(these, lambda r: r["pass"][c])
        for c in COLUMNS:
            out["human"][c] = human_matched(rates[s][c], [r for r in these if kept(r)]) if s in SETS else None
        for name, value, base in (("ended_itself", lambda r: r["ended_itself"], lambda r: True), ("loop_full", lambda r: r["loop_full"], lambda r: True),
                                  ("loop_kept", lambda r: r["loop_text"], kept), ("ended_itself_kept", lambda r: r["ended_itself"], kept), ("finished_kept", lambda r: r["finished"], kept),
                                  ("cut_kept", lambda r: not r["finished"], kept), ("not_finished", lambda r: not r["finished"], lambda r: True), ("second_item_kept", lambda r: r["second_item"], kept),
                                  ("empty", lambda r: r["thrown_out"] == "empty", lambda r: True), ("other_script", lambda r: r["thrown_out"] == "other script", lambda r: True),
                                  ("under_150", lambda r: r["thrown_out"] == "under 150 words", lambda r: True),
                                  *((f"cut_{k.split()[0]}_kept", lambda r, k=k: r["cut_by"] == k, kept) for k in ("length rule", "token limit", "unfinished last sentence"))):
            out[name] = by_question(these, value, base)
        lengths = [r["words"] for r in these if kept(r)]
        out["median_words_kept"] = float(np.median(lengths)) if lengths else None
        return out

    pick = lambda **want: [r for r in rows if all(r[k] == v for k, v in want.items())]
    for s in SETS:
        for t in SETTINGS:
            cells = {(m, f): describe(pick(set=s, setting=t, size=m, framing=f), s) for m in SIZES for f in FRAMINGS}
            for (m, f), c in cells.items():
                result["cells"][f"{m}|{f}|{t}|{s}"] = c
            head = f"question set {s}, {t.replace('t', 'temperature ')}"
            seen = {"current": "current (seen)", "S": "S (seen)", "N1": "N1 (new)", "N2": "N2 (new)"}
            lines += table(f"Pass rate out of kept answers, {head}", ["model", "prompt", "kept of 400", *(NAMES[c] for c in COLUMNS), "human all three, same lengths"],
                           [[m, seen[f], int(c["kept"]["k"]), *(cell(c["of_kept"][d]) for d in COLUMNS), cell(c["human"]["all_three"])] for (m, f), c in cells.items()])
            lines += table(f"Pass rate out of all answers, {head}", ["model", "prompt", *(NAMES[c] for c in COLUMNS), "human all three, same lengths"],
                           [[m, seen[f], *(cell(c["of_all"][d]) for d in COLUMNS), cell(c["human"]["all_three"])] for (m, f), c in cells.items()])
            lines += table(f"Human rate at the lengths of the kept answers, {head}", ["model", "prompt", *(NAMES[c] for c in COLUMNS)],
                           [[m, seen[f], *(cell(c["human"][d]) for d in COLUMNS)] for (m, f), c in cells.items()])
            lines += table(f"Shape of the answers, {head}", ["model", "prompt", "thrown out", "ended by itself", "loops, full output", "loops, kept text", "kept: cut in any way", "kept: ended by itself", "kept: over the length rule", "kept: else, token limit",
                                                            "kept: else, unfinished last sentence dropped", "kept: starts a second item", "median words kept"],
                           [[m, seen[f], pct(1 - c["kept"]["rate"]), *(pct(c[k]["rate"]) for k in ("ended_itself", "loop_full", "loop_kept", "cut_kept", "ended_itself_kept", "cut_length_kept", "cut_token_kept", "cut_unfinished_kept", "second_item_kept")),
                             c["median_words_kept"]] for (m, f), c in cells.items()])
    # The frozen choice of the best framing uses the two detectors that may select. RoBERTa may not.
    body, chosen = [], {}
    for m in SIZES:
        totals = {f: by_question(pick(size=m, framing=f), lambda r: r["pass"]["two_selectors"]) for f in FRAMINGS}
        thr = {f: by_question(pick(size=m, framing=f), lambda r: r["pass"]["all_three"]) for f in FRAMINGS}
        best = lambda names: max(names, key=lambda f: (totals[f]["k"], -sum(r["loop_full"] for r in pick(size=m, framing=f))))
        chosen[m] = {"best_new": best(("N1", "N2")), "best_document": best(("S", "N1", "N2"))}
        result["best"][m] = chosen[m] | {"two_selectors_of_all": totals, "all_three_of_all": thr}
        body += [[m, f, cell(totals[f]), cell(thr[f]), " and ".join(k.replace("_", " ") for k, v in chosen[m].items() if v == f)] for f in FRAMINGS]
    lines += table("Choice of the best framing: pass rate out of all answers, both sets and both settings together", ["model", "prompt", NAMES["two_selectors"], NAMES["all_three"], "chosen as"], body)
    result["against_current"], body = {}, []
    for s in SETS:
        for t in SETTINGS:
            for m in SIZES:
                for f in FRAMINGS[1:]:
                    diff = {c: defaultdict(float) for c in COLUMNS}
                    for r in pick(set=s, setting=t, size=m):
                        if r["framing"] in (f, "current"):
                            for c in COLUMNS:
                                diff[c][r["qid"]] += (1 if r["framing"] == f else -1) * r["pass"][c] / prompts_.ANSWERS
                    out = {}
                    for c in COLUMNS:
                        v = np.array([diff[c][k] for k in sorted(diff[c])])
                        means = v[np.random.default_rng(0).integers(0, len(v), (DRAWS, len(v)))].mean(1)
                        out[c] = [float(v.mean()), *map(float, np.percentile(means, [2.5, 97.5]))]
                    result["against_current"][f"{m}|{f}|{t}|{s}"] = out
                    body.append([s, t.replace("t", ""), m, f, *("{:+.1f} ({:+.1f} to {:+.1f})".format(*(100 * x for x in out[c])) for c in COLUMNS)])
    lines += table("Difference from the current prompt on the same questions, points, out of all answers", ["set", "temperature", "model", "prompt", *(NAMES[c] for c in COLUMNS)], body)
    (OUT / "TABLES.md").write_text("\n".join(lines))
    (OUT / "tables.json").write_text(json.dumps(result, indent=1) + "\n")

    questions = {q["qid"]: q["question"] for q in json.loads((OUT / "questions.json").read_text())["questions"]}
    text = ["# Ten random answers per model, best new framing", "", "Drawn with a fixed seed from all answers of that framing, thrown-out ones included. Nothing was picked. The full output is shown; "
            "**[CUT]** marks where the length rule ends the scored text (the scored text is also cleaned of markdown and line breaks).", ""]
    for m in SIZES:
        f = chosen[m]["best_new"]
        pool = pick(size=m, framing=f)
        text += [f"## {m}, {f}", ""]
        for i, r in enumerate(random.Random(f"{SEED}samples{m}").sample(pool, 10), 1):
            state = f"thrown out ({r['thrown_out']})" if r["thrown_out"] else "kept, " + ", ".join(f"{NAMES[d]} {'human' if r['pass'][d] else 'AI'}" for d in CLEAN)
            text += [f"### {m} {i}. {questions[r['qid']]}", "", f"{r['set']} question, {r['setting'].replace('t', 'temperature ')}. {state}. {r['words']} of {r['words_generated']} words used. "
                     f"{'Ended by itself' if r['ended_itself'] else 'Stopped at the token limit'}{'' if r['finished'] else ', cut: ' + r['cut_by'] if r['cut_by'] else ''}.{' Loop.' if r['loop_full'] else ''}", "",
                     *("> " + line for line in mark(r).split("\n")), ""]
    (OUT / "SAMPLES.md").write_text("\n".join(text))
    fields = ["id", "qid", "set", "size", "framing", "setting", "answer", "words", "words_generated", "gen_tokens", "thrown_out", "ended_itself", "cut_by", "over_300", "over_511_tokens", "unfinished_tail", "finished", "loop_full", "loop_text", "second_item", *CLEAN]
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fields, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(r | {d: r["p"][d] if "p" in r else "" for d in CLEAN} for r in rows)
    (OUT / "answers.csv.gz").write_bytes(gzip.compress(buffer.getvalue().encode(), mtime=0))
    print("\n".join(lines))


def mark(r):
    """The raw output with [CUT] after the last scored word: the place where cleaning what comes before gives the scored text."""
    raw = r["raw"]
    if r["text"] == canonicalise(raw) or not r["words"]:
        return raw
    ends = [m.end() for m in re.finditer(r"\S+", raw)]
    end = next((e for e in ends if canonicalise(raw[:e]) == r["text"]), None)
    if end is None:  # an emphasis mark or quote left open at the cut
        end = min(ends, key=lambda e: (abs(len(canonicalise(raw[:e]).split()) - r["words"]), e))
    return raw[:end] + " **[CUT]**" + raw[end:]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=("step1-settings", "report"))
    {"step1-settings": step1_settings, "report": report}[parser.parse_args().what]()
