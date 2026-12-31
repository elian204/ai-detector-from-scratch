#!/usr/bin/env python3
"""The step 1 report tables, from the scores of 08_evaluate.py and 09_score_report_sets.py. Runs on a CPU.

A text "passes" when the detector calls it human, P(AI) < 0.5. Human pass rates carry a bootstrap interval over
source groups, because many texts come from one book or paper. Other cells carry a Wilson interval.
"""

import importlib
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT / "src"), str(Path(__file__).parent)]
evaluate = importlib.import_module("08_evaluate")
ROOT, OUT, jsonl, wilson = evaluate.ROOT, evaluate.OUT, evaluate.jsonl, evaluate.wilson

OLD, CLEAN = ("old_qwen3", "old_distilbert"), ("clean_qwen3", "clean_distilbert", "clean_roberta_web")
ALL = OLD + CLEAN
SHORT = {"old_qwen3": "old Qwen3", "old_distilbert": "old DistilBERT", "clean_qwen3": "clean Qwen3",
         "clean_distilbert": "clean DistilBERT", "clean_roberta_web": "clean RoBERTa"}
FLIP_BANDS = (("up to 60", 0, 60), ("61-120", 61, 120), ("121-300", 121, 300), ("over 300", 301, 10**6))
HUMAN_BANDS = (("under 120", 0, 119), ("120-300", 120, 300), ("over 300", 301, 10**6), ("150-300", 150, 300))
EXPLAIN = ("openstax", "wikimedia", "stackexchange", "fineweb-edu", "fineweb", "eli5")
SOURCES = EXPLAIN + ("arxiv", "plos", "pmc", "gutenberg", "personal-blog", "website", "ml-q-and-ai", "cnn")
report, lines = {}, []


def rate(rows, fn):
    k, n = sum(map(fn, rows)), len(rows)
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "ci": wilson(k, n)}


def clustered(rows, fn, draws=1000):
    if not rows:
        return rate(rows, fn)
    groups = defaultdict(lambda: [0, 0])
    for r in rows:
        groups[r["group"]][0] += fn(r)
        groups[r["group"]][1] += 1
    cells, rng, means = list(groups.values()), random.Random(0), []
    for _ in range(draws):
        pick = rng.choices(cells, k=len(cells))
        means.append(sum(c[0] for c in pick) / sum(c[1] for c in pick))
    means.sort()
    out = rate(rows, fn)
    return out | {"groups": len(cells), "ci": [round(means[int(0.025 * draws)], 4), round(means[int(0.975 * draws) - 1], 4)]}


def pct(x):
    return "-" if not x["n"] else f"{100 * x['k'] / x['n']:.1f}%"


def table(title, head, body):
    lines.extend([f"### {title}", "", "| " + " | ".join(head) + " |", "|" + "|".join(["---"] + ["---:"] * (len(head) - 1)) + "|"])
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in body)
    lines.append("")


def main():
    items = jsonl(ROOT / "report-items.jsonl")
    scores = {d: json.loads((ROOT / f"report-scores-{d}.json").read_text()) for d in ALL}
    for r in items:
        r["p"] = {d: scores[d].get(r["text"], 1.0) for d in ALL}  # an empty text cannot pass
        r["q"] = {d: scores[d][r["cut"]] for d in ALL} if r["cut"] else None
    passes = lambda d: (lambda r: all(r["p"][c] < 0.5 for c in CLEAN) if d == "all_three" else r["p"][d] < 0.5)
    between = lambda rows, low, high: [r for r in rows if low <= r["words"] <= high]

    # 1. human pass rate
    human = [r for r in items if r["part"] == "human"]
    report["human"] = {}
    for form in ("window", "opening"):
        rows_f = [r for r in human if r["form"] == form]
        report["human"][form] = {}
        for det in ALL + ("all_three",):
            res = {}
            for source in SOURCES + ("ALL", "EXPLAIN"):
                rows = [r for r in rows_f if source == "ALL" or r["source"] == source or source == "EXPLAIN" and r["source"] in EXPLAIN]
                if rows:
                    res[source] = {b: clustered(between(rows, lo, hi), passes(det)) for b, lo, hi in HUMAN_BANDS} | {"all": clustered(rows, passes(det))}
            report["human"][form][det] = res
        for det in CLEAN + ("all_three",):
            res = report["human"][form][det]
            table(f"Human text called human, {SHORT.get(det, 'all three clean detectors')}, {form}", ["source", *(b for b, _, _ in HUMAN_BANDS), "all lengths", "95% CI", "texts", "source groups"],
                  [[s, *(f"{pct(c[b])} ({c[b]['n']})" for b, _, _ in HUMAN_BANDS), pct(c["all"]), "{:.0f}-{:.0f}".format(*(100 * x for x in c["all"]["ci"])), c["all"]["n"], c["all"]["groups"]] for s, c in res.items()])

    # 2 and 3. flips by length, with direction
    def flips(rows, det):
        rows = [r for r in rows if r["q"]]
        ai_human = sum(r["p"][det] >= 0.5 > r["q"][det] for r in rows)
        human_ai = sum(r["p"][det] < 0.5 <= r["q"][det] for r in rows)
        called_ai = sum(r["p"][det] >= 0.5 for r in rows)
        return {"n": len(rows), "k": ai_human + human_ai, "rate": round((ai_human + human_ai) / len(rows), 4) if rows else None, "ci": wilson(ai_human + human_ai, len(rows)),
                "ai_to_human": ai_human, "human_to_ai": human_ai, "called_ai_before": called_ai, "called_human_before": len(rows) - called_ai,
                "human_before": round(1 - called_ai / len(rows), 4) if rows else None}

    def words_lost(rows):
        lost = [r["words"] - r["words_cut"] for r in rows if r["q"]]
        return {"median_words": statistics.median(r["words"] for r in rows if r["q"]), "median_words_cut": statistics.median(lost), "mean_words_cut": round(statistics.mean(lost), 1)} if lost else {}

    ladder = [r for r in items if r["part"] == "ladder"]
    ladder = [r for r in ladder if r["q"]]
    windows = [r for r in items if r["part"] == "ai" and r["form"] == "window" and r["model"] == "original_ai"]
    stages = {s: [r for r in ladder if r["stage"] == s] for s in ("raw", "canonical", "raw_inner", "canonical_inner")} | {"window": windows}
    report["flip_stages"] = {}
    for stage, rows in stages.items():
        report["flip_stages"][stage] = {"size": words_lost(rows)} | {
            det: {b: flips(between(rows, lo, hi), det) for b, lo, hi in FLIP_BANDS} | {"all": flips(rows, det),
                  "over 300, fits 512 tokens": flips([r for r in between(rows, 301, 10**6) if r["distilbert_tokens"] <= 512], det)} for det in ALL}
    for det in ALL:
        cols = [b for b, _, _ in FLIP_BANDS] + ["over 300, fits 512 tokens", "all"]
        table(f"Flips on the original AI test texts at each cleaning stage, {SHORT[det]}", ["stage", *cols, "called human before the cut"],
              [[s, *(f"{pct(v[det][c])} ({v[det][c]['n']})" for c in cols), f"{100 * v[det]['all']['called_human_before'] / v[det]['all']['n']:.1f}%"] for s, v in report["flip_stages"].items()])

    # The same 497 texts at every stage, down to the windows of the fixed check
    saved = {d: json.loads((ROOT / f"eval-scores-{d}.json").read_text()) for d in ALL}
    main_eval = json.loads((OUT / "evaluation.json").read_text())
    by_stage = {s: {r["id"].replace("main:", "rasbt:"): r for r in ladder if r["stage"] == s} for s in ("raw", "canonical", "raw_inner", "canonical_inner")}
    fixed_ids = [r["id"] for r in saved[ALL[0]]["own_original_ai"]]
    common = [i for i in fixed_ids if all(i in v for v in by_stage.values())]
    short = [i for i in common if by_stage["raw"][i]["distilbert_tokens"] <= 512]
    report["flip_paired"], body = {"fixed_set": len(fixed_ids), "with_every_stage": len(common), "raw_fits_512": len(short)}, []
    for det in ALL:
        fixed = {r["id"]: r for r in saved[det]["own_original_ai"]}
        cells = {}
        for label, ids in (("all", common), ("raw_fits_512", short)):
            cells[label] = {s: flips([v[i] for i in ids], det) for s, v in by_stage.items()}
            k = sum((fixed[i]["original"] < 0.5) != (fixed[i]["ends_cut"] < 0.5) for i in ids)
            cells[label]["fixed_window"] = {"k": k, "n": len(ids), "rate": round(k / len(ids), 4)}
            body.append([SHORT[det], f"{label} ({len(ids)})", *(pct(c) for c in cells[label].values())])
        report["flip_paired"][det] = cells
    table("Flips on the same original AI texts at every stage", ["detector", "texts", "raw", "canonicalised", "outer sentences dropped", "both", "both, then a short window (the fixed check)"], body)
    # Can DistilBERT see that the end was cut, before the text is shortened to a window?
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(PROJECT / "models/distilbert")
    seen = lambda text: tok(text, truncation=True, max_length=512)["input_ids"][:511]
    end_visible = lambda r: seen(r["text"][r["text"].find(r["cut"]):]) != seen(r["cut"])
    fixed = {r["id"]: r for r in saved["old_distilbert"]["own_original_ai"]}
    report["distilbert_end_visible"], body = {}, []
    for want in (False, True):
        ids = [i for i in common if end_visible(by_stage["canonical_inner"][i]) == want]
        k = sum((fixed[i]["original"] < 0.5) != (fixed[i]["ends_cut"] < 0.5) for i in ids)
        cell = {"n": len(ids), "before_window": flips([by_stage["canonical_inner"][i] for i in ids], "old_distilbert")["k"], "in_window": k}
        report["distilbert_end_visible"]["visible" if want else "invisible"] = cell
        body.append(["yes" if want else "no", *cell.values()])
    table("Old DistilBERT, cleaned text without outer sentences: can it see the cut end?", ["end cut visible before shortening", "texts", "flips before shortening", "flips in the short window"], body)
    report["flip_sides"] = {d: {v: main_eval[d]["own_original_ai"][v]["flips"] / main_eval[d]["own_original_ai"][v]["n"] for v in ("start_cut", "end_cut", "ends_cut")} for d in ALL}
    table("Which end matters, original AI windows of the fixed check", ["detector", "start cut only", "end cut only", "both"], [[SHORT[d], *(f"{100 * x:.1f}%" for x in v.values())] for d, v in report["flip_sides"].items()])
    long_raw = [r for r in by_stage["raw"].values() if r["words"] > 300]
    report["long_raw"] = {"n": len(long_raw), "fit_distilbert": sum(r["distilbert_tokens"] <= 512 for r in long_raw), "min_words": min(r["words"] for r in long_raw), "median_words": statistics.median(r["words"] for r in long_raw)}
    report["flip_stage_sizes"] = {s: v["size"] for s, v in report["flip_stages"].items()}
    table("Size of the texts and of the cut", ["stage", "median words", "median words cut", "mean words cut"], [[s, *v.values()] for s, v in report["flip_stage_sizes"].items()])

    groups = {"human, main sources": lambda r: r["part"] == "human" and r["corpus"] == "main", "human, web": lambda r: r["part"] == "human" and r["corpus"] == "web",
              "human, ELI5 and news": lambda r: r["part"] == "human" and r["corpus"] == "unseen", "original AI": lambda r: r["part"] == "ai" and r["model"] == "original_ai",
              "base model": lambda r: r["part"] == "ai" and r["model"] in ("0.6b", "4b"), "instruct (Qwen 7B, Falcon)": lambda r: r["part"] == "ai" and r["model"] in ("qwen7b", "falcon7b")}
    report["flips_by_length"] = {}
    win = [r for r in items if r.get("form") == "window"]
    for det in ALL:
        report["flips_by_length"][det] = {g: {b: flips(between([r for r in win if f(r)], lo, hi), det) for b, lo, hi in FLIP_BANDS} | {"all": flips([r for r in win if f(r)], det)} for g, f in groups.items()}
        cell = lambda c: f"{pct(c)} ({c['ai_to_human']} / {c['human_to_ai']} of {c['n']})" if c["n"] else "-"
        table(f"Flips by length, {SHORT[det]}: rate (AI to human / human to AI of n)", ["text", *(b for b, _, _ in FLIP_BANDS), "all"],
              [[g, *(cell(v[b]) for b, _, _ in FLIP_BANDS), cell(v["all"])] for g, v in report["flips_by_length"][det].items()])

    report["direction"], body = {}, []
    for name in saved[ALL[0]]:
        for det in ALL:
            rows = saved[det][name]
            a = sum(r["original"] >= 0.5 > r["ends_cut"] for r in rows)
            h = sum(r["original"] < 0.5 <= r["ends_cut"] for r in rows)
            assert a + h == main_eval[det][name]["ends_cut"]["flips"] and a == main_eval[det][name]["ends_cut"]["flips_to_human"]
            called = sum(r["original"] >= 0.5 for r in rows)
            report["direction"].setdefault(det, {})[name] = {"n": len(rows), "flips": a + h, "rate": round((a + h) / len(rows), 4), "ai_to_human": a, "called_ai": called, "human_to_ai": h, "called_human": len(rows) - called}
        body.append([f"{name} ({len(rows)})", *("{ai_to_human} / {human_to_ai} ({r:.1f}%)".format(r=100 * report["direction"][d][name]["flips"] / report["direction"][d][name]["n"], **report["direction"][d][name]) for d in ALL)])
    table("The fixed check, by direction: AI to human / human to AI (flip rate)", ["test set (texts)", *(SHORT[d] for d in ALL)], body)

    # 4. AI text that passes, by model and prompt type
    origin = {}
    for corpus in ("main", "web"):
        for r in jsonl(ROOT / f"data/{corpus}-test.jsonl"):
            origin[r["id"]] = r["origin"]
    kinds = {(p.stem.split("-")[0], r["id"]): r.get("kind") for p in (ROOT / "prompts").glob("*-*.jsonl") for r in jsonl(p)}
    report["ai_pass_fixed_sets"], body = {}, []
    for name in ("own_base", "web_ai"):
        cells = defaultdict(list)
        for i, r in enumerate(saved[ALL[0]][name]):
            corpus, key = r["id"].split(":", 2)[1:]
            model = origin[r["id"]].split("_")[1]
            row = {d: saved[d][name][i]["original"] < 0.5 for d in ALL}
            assert all(saved[d][name][i]["id"] == r["id"] for d in ALL)
            row["all_three"] = all(row[d] for d in CLEAN)
            for m, k in ((model, kinds[(corpus, key)]), ("all", kinds[(corpus, key)]), (model, "all"), ("all", "all")):
                cells[(m, k)].append(row)
        for (m, k), rows in sorted(cells.items()):
            res = {d: rate(rows, lambda r, d=d: r[d]) for d in ALL + ("all_three",)}
            report["ai_pass_fixed_sets"][f"{name}|{m}|{k}"] = res
            body.append([name, m, k, len(rows), *(pct(res[d]) for d in ALL + ("all_three",))])
    table("AI text called human, the fixed test sets, uncut", ["set", "model", "prompt type", "texts", *(SHORT[d] for d in ALL), "all three clean"], body)
    report["ai_pass_step2_shape"], body = {}, []
    ai = [r for r in items if r["part"] == "step2_shape"]
    for model in ("0.6b", "4b", "qwen7b", "falcon7b"):
        for kind in ("qa", "doc"):
            rows = [r for r in ai if (r["model"], r["kind"]) == (model, kind)]
            res = {d: rate(rows, passes(d)) for d in ALL + ("all_three",)} | {"shortened": sum(r["shortened"] for r in rows)}
            report["ai_pass_step2_shape"][f"{model}|{kind}"] = res
            body.append([model, kind, len(rows), res["shortened"], *(pct(res[d]) for d in ALL + ("all_three",))])
    table("AI text called human in the shape of a step 2 answer: real opening, whole sentences, 150-300 words", ["model", "prompt type", "texts", "of them shortened to 300 words", *(SHORT[d] for d in ALL), "all three clean"], body)

    report["flips_step2_shape"], body = {}, []
    for model in ("0.6b", "4b"):
        for kind in ("qa", "doc"):
            res = {d: flips([r for r in ai if (r["model"], r["kind"]) == (model, kind)], d) for d in CLEAN}
            report["flips_step2_shape"][f"{model}|{kind}"] = res
            body.append([model, kind, *(f"{pct(c)} ({c['ai_to_human']} / {c['human_to_ai']} of {c['n']})" for c in res.values())])
    exact = {}
    for g, f in groups.items():
        exact[g] = {d: flips(between([r for r in win if f(r)], 150, 300), d) for d in CLEAN}
        body.append([f"windows of 150-300 words: {g}", "-", *(f"{pct(c)} ({c['ai_to_human']} / {c['human_to_ai']} of {c['n']})" for c in exact[g].values())])
    report["flips_150_300"] = exact
    table("Flips at the step 2 length, 150-300 words: rate (AI to human / human to AI of n)", ["text", "prompt type", *(SHORT[d] for d in CLEAN)], body)

    # 5. trained runs
    report["trained"], body = {}, []
    trained = [r for r in items if r["part"] == "trained"]
    logit = lambda p: __import__("math").log(max(p, 1e-9) / max(1 - p, 1e-9))
    for run in dict.fromkeys(r["run"] for r in trained):
        for stage in ("raw", "cleaned"):
            side = {s: {r["id"]: r for r in trained if (r["run"], r["stage"], r["side"]) == (run, stage, s)} for s in ("trained", "base")}
            assert side["trained"].keys() == side["base"].keys() and len(side["base"]) == 50
            band = [k for k, r in side["trained"].items() if r["in_band"]]
            res = {"n": 50, "in_band": len(band), "empty_trained": sum(not r["text"].strip() for r in side["trained"].values())}
            for d in ALL + ("all_three", "both_old"):
                fn = passes(d) if d != "both_old" else (lambda r: all(r["p"][o] < 0.5 for o in OLD))
                t, b = ({k: fn(r) for k, r in side[s].items()} for s in ("trained", "base"))
                res[d] = {"trained": sum(t.values()), "base": sum(b.values()), "gained": sum(t[k] and not b[k] for k in t), "lost": sum(b[k] and not t[k] for k in t),
                          "trained_in_band": sum(t[k] for k in band), "base_in_band": sum(b[k] for k in band)}
                if d in ALL:
                    gap = {k: logit(side["base"][k]["p"][d]) - logit(side["trained"][k]["p"][d]) for k in t if side["trained"][k]["text"].strip()}
                    for name, keys in (("shift", list(gap)), ("shift_in_band", [k for k in band if k in gap])):
                        rng, diff = random.Random(0), [gap[k] for k in keys]
                        means = sorted(statistics.mean(rng.choices(diff, k=len(diff))) for _ in range(2000))
                        res[d][name] = [round(statistics.mean(diff), 2), round(means[50], 2), round(means[1949], 2)]
            res["words"] = {s: statistics.median(r["words"] for r in side[s].values()) for s in side}
            report["trained"][f"{run}|{stage}"] = res
            body.append([run, stage, *(f"{res[d]['base']} → {res[d]['trained']}" for d in ALL + ("all_three",)), *("{} ({} to {})".format(*res[d]["shift"]) for d in CLEAN), res["in_band"], *("{} ({} to {})".format(*res[d]["shift_in_band"]) for d in CLEAN)])
    table("Trained runs, answers called human of 50: base → trained", ["run", "text", *(SHORT[d] for d in ALL), "all three clean", *(f"shift, {SHORT[d]}" for d in CLEAN), "pairs of matched length", *(f"shift there, {SHORT[d]}" for d in CLEAN)], body)

    report["pool"], body = {}, []
    for name in ("pool_4b", "pool_0.6b"):
        for stage in ("raw", "cleaned"):
            rows = [r for r in items if r["part"] == "pool" and r["source"] == name and r["stage"] == stage]
            report["pool"][f"{name}|{stage}"] = {d: flips(rows, d) for d in ALL} | {"size": words_lost(rows)}
            body.append([name, stage, *(f"{pct(report['pool'][f'{name}|{stage}'][d])}" for d in ALL)])
    table("Flips on the answer pools", ["pool", "text", *(SHORT[d] for d in ALL)], body)

    (OUT / "report-tables.json").write_text(json.dumps(report, indent=1))
    (OUT / "TABLES.md").write_text("# Step 1 tables\n\nGenerated by `scripts/23_clean-detectors/10_report_tables.py`. The reading is in README.md.\n\n" + "\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
