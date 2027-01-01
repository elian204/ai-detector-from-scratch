"""Tables of the novelty test. Called by 15_novelty_test.py report."""

import importlib
import json
from collections import defaultdict

import numpy as np

test_ = importlib.import_module("15_novelty_test")
tables_ = importlib.import_module("13_step2_tables")
boot, cell, table, jsonl = tables_.boot, tables_.cell, tables_.table, test_.jsonl
PAIRS = {"Qwen3": ("clean_qwen3", "copy_qwen3"), "DistilBERT": ("clean_distilbert", "copy_distilbert")}
FRAMINGS = ("N1", "N2", "N3", "current", "S")


def main(only=None):
    if only:
        for name in set(PAIRS) - {only}:
            del PAIRS[name]
    files = {name: json.loads((test_.DATA / f"scores-{name}.json").read_text()) for pair in PAIRS.values() for name in pair}
    score = {name: f["scores"] for name, f in files.items()}
    training = set().union(*(test_.runs(r["clean_text"]) for split in test_.PER_MODEL for r in jsonl(test_.ROOT / f"data/main-n1-{split}.jsonl")))
    answers = test_.step2_answers() + jsonl(test_.DATA / "n3-answers.jsonl")
    overlap = {r["id"] for r in answers if not r["thrown_out"] and test_.runs(r["text"]) & training}
    answers = [r for r in answers if r["id"] not in overlap]
    human = test_.human_texts()
    sets = sorted({r["set"] for r in human})
    columns = [*PAIRS, "both"]
    shown = [only] if only else columns
    passes_ = f"passes {only}" if only else "passes both detectors"

    def human_rate(passes, which):
        docs = defaultdict(list)
        for r in human:
            if r["set"] == which:
                docs[r["group"]].append(passes(r["text"]))
        return boot([np.mean(v) for v in docs.values()], [1] * len(docs))

    def passer(version, column, limits):
        names = [PAIRS[c][version] for c in (PAIRS if column == "both" else [column])]
        return lambda text: all(score[n][text] < limits[n] for n in names)

    def everything(limits):
        out = {}
        for version, tag in enumerate(("original", "copy")):
            for column in columns:
                ok = passer(version, column, limits)
                for which in sets:
                    out[f"human|{which}|{column}|{tag}"] = human_rate(ok, which)
                for f in FRAMINGS:
                    for size in ("all", "0.6b", "4b", "8b"):
                        for s in ("both sets", "reserved", "eli5"):
                            rows = [r for r in answers if r["framing"] == f and size in ("all", r["size"]) and s in ("both sets", r["set"])]
                            value = lambda r: not r["thrown_out"] and ok(r["text"])
                            out[f"{f}|{size}|{s}|{column}|{tag}|kept"] = tables_.by_question(rows, value, lambda r: not r["thrown_out"])
                            out[f"{f}|{size}|{s}|{column}|{tag}|all"] = tables_.by_question(rows, value)
        return out

    def kept_share(framing, limits, draws=4000):
        """Copy's pass rate over the original's, both detectors, kept answers, with a paired bootstrap over questions."""
        per = defaultdict(lambda: np.zeros(3))
        for r in answers:
            if r["framing"] == framing and not r["thrown_out"]:
                per[r["qid"]] += (1, passer(0, "both", limits)(r["text"]), passer(1, "both", limits)(r["text"]))
        keys = sorted(per)
        if not keys:
            return None
        values, strata = np.array([per[k] for k in keys]), np.array([k.split(":")[0] for k in keys])
        n, old, new = values.sum(0)
        rng = np.random.default_rng(0)
        pick = np.concatenate([rng.choice(np.flatnonzero(strata == s), (draws, (strata == s).sum())) for s in np.unique(strata)], axis=1)
        sums = values[pick].sum(1)
        sums = sums[sums[:, 1] > 0]
        if not len(sums):
            return None
        ratio = sums[:, 2] / sums[:, 1]
        return {"original": old / n, "copy": new / n, "kept": new / old if old else None, "ci": [float(x) for x in np.percentile(ratio, [2.5, 97.5])]}

    def human_kept(limits, draws=4000):
        """The same for the average of the human sets: documents are resampled within each set, both versions together."""
        rng, means = np.random.default_rng(0), []
        for which in sets:
            docs = defaultdict(list)
            for r in human:
                if r["set"] == which:
                    docs[r["group"]].append([passer(v, "both", limits)(r["text"]) for v in (0, 1)])
            v = np.array([np.mean(d, axis=0) for d in docs.values()])
            means.append(v[rng.integers(len(v), size=(draws, len(v)))].mean(1))
        old, new = np.mean(means, axis=0).T
        return {"kept_ci": [float(x) for x in np.percentile(new / old, [2.5, 97.5])], "fall_ci": [float(x) for x in np.percentile(old - new, [2.5, 97.5])]}

    half = {n: 0.5 for n in score}
    result = {"weights_sha256": {n: f["weights_sha256"] for n, f in files.items()}, "left_out_overlap_with_training": sorted(overlap), "at 0.5": everything(half)}
    # Each copy's threshold moved so that its human rate, averaged over the three sets, equals the original's.
    limits = dict(half)
    for column, (old, new) in PAIRS.items():
        target = np.mean([result["at 0.5"][f"human|{w}|{column}|original"]["rate"] for w in sets])
        grid = sorted({score[new][r["text"]] for r in human}) + [float("inf")]
        rate = lambda t: np.mean([human_rate(lambda x: score[new][x] < t, w)["rate"] for w in sets])
        lo, hi = 0, len(grid) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            lo, hi = (lo, mid) if rate(grid[mid]) >= target else (mid + 1, hi)
        # The closest rate that can be reached: a text passes strictly below the threshold.
        limits[new] = min(grid[max(lo - 1, 0) : lo + 1], key=lambda t: abs(rate(t) - target))
    result["thresholds at the original human rate"] = limits
    result["same human rate"] = everything(limits)

    verdict = {}
    for name, at in (("at 0.5", half), ("same human rate", limits)):
        res = result[name]
        people = {w: [res[f"human|{w}|both|{t}"]["k"] / res[f"human|{w}|both|{t}"]["n"] for t in ("original", "copy")] for w in sets}
        falls = [a - b for a, b in people.values()]
        ai = {f: kept_share(f, at) for f in FRAMINGS}
        kept = {f: v and v["kept"] for f, v in ai.items()}
        if kept["N1"] is None or kept["N1"] > 0.5:
            label = "no reading: the N1 pass rate did not fall to half or less"
        elif np.mean(falls) > 0.05 or max(falls) > 0.10:
            label = "no reading: human text fell too much"
        elif any(ai[f] is None or ai[f]["original"] < 0.10 for f in ("N2", "N3")):
            label = "inconclusive: the originals pass N2 or N3 too rarely to see a fall"
        elif max(kept["N2"], kept["N3"]) <= 0.5:
            label = "mostly novelty"
        elif min(kept["N2"], kept["N3"]) >= 0.8:
            label = "holds up against N1 training"
        else:
            label = "mixed"
        verdict[name] = {"human_passes_both": people, "human_average": [float(np.mean([p[i] for p in people.values()])) for i in (0, 1)], "human_paired_95": human_kept(at), "model_text": ai, "label": label}
    result["verdict"] = verdict

    own = [r for r in jsonl(test_.ROOT / "data/main-test.jsonl")]
    result["original_test_split"] = {n: {"human_right": float(np.mean([score[n][r["clean_text"]] < 0.5 for r in own if r["label"] == 0])),
                                         "ai_right": {o: float(np.mean([score[n][r["clean_text"]] >= 0.5 for r in own if r["origin"] == o])) for o in sorted({r["origin"] for r in own if r["label"]})}}
                                     for n in score}
    test_.OUT.mkdir(parents=True, exist_ok=True)
    saved = result
    if only:  # "both" stands for the one detector here, so it is left out of the file, and the note says so
        saved = {"note": f"Only {only} has an original and a copy. The other copy failed in training. Joint rates of two copies do not exist."} | result
        for name in ("at 0.5", "same human rate"):
            saved[name] = {k: v for k, v in result[name].items() if "|both|" not in k}
        saved["verdict"] = {n: {(f"human_passes_{only.lower()}" if k == "human_passes_both" else k): x for k, x in v.items()} for n, v in verdict.items()}
    (test_.OUT / "tables.json").write_text(json.dumps(saved, indent=1) + "\n")

    lines = ["# Novelty test tables", "", "Generated by `scripts/23_clean-detectors/15_novelty_test.py report`. Every cell is original, then copy, on the same texts. Intervals are 95%, over questions or source documents.", ""]
    for name in ("at 0.5", "same human rate"):
        res = result[name]
        two = lambda key, tail="": f"{cell(res[f'{key}|original{tail}'])} → {cell(res[f'{key}|copy{tail}'])}"
        title = "threshold 0.5" if name == "at 0.5" else "each copy at the original's human rate"
        lines += table(f"Human text that passes, 150-300 words, {title}", ["set", "documents", *shown], [[w, int(res[f"human|{w}|both|copy"]["n"]), *(two(f"human|{w}|{c}") for c in shown)] for w in sets])
        for base in ("kept", "all"):
            lines += table(f"Model text that passes, out of {base} answers, {title}", ["prompt", "model", "questions", *shown],
                           [[f, size, s, *(two(f"{f}|{size}|{s}|{c}", f"|{base}") for c in shown)] for f in FRAMINGS for size, s in
                            [("all", "both sets")] + [(z, s) for s in ("reserved", "eli5") for z in ("0.6b", "4b", "8b")]])
        v = verdict[name]
        lines += table(f"Main numbers: {passes_}, {title}", ["text", "", "original", "copy", "share of the old rate kept"],
                       [["human, average of the three sets", "", *(f"{100 * x:.1f}%" for x in v["human_average"]), f"{100 * v['human_average'][1] / v['human_average'][0]:.0f}% ({100 * v['human_paired_95']['kept_ci'][0]:.0f}-{100 * v['human_paired_95']['kept_ci'][1]:.0f})"]]
                       + [[f, "all models and questions", f"{100 * m['original']:.1f}%", f"{100 * m['copy']:.1f}%", f"{100 * m['kept']:.0f}% ({100 * m['ci'][0]:.0f}-{100 * m['ci'][1]:.0f})"] for f, m in v["model_text"].items() if m and m["kept"] is not None])
        lines += [f"**{'The rule of PLAN.md applied to ' + only + ' alone, as a description' if only else 'Reading by the rule fixed in PLAN.md'} ({title}): {verdict[name]['label']}.**", ""]
    lines += table("Right on the original test split", ["detector", "human", *sorted(next(iter(result["original_test_split"].values()))["ai_right"])],
                   [[n, f"{100 * v['human_right']:.1f}%", *(f"{100 * v['ai_right'][o]:.1f}%" for o in sorted(v["ai_right"]))] for n, v in result["original_test_split"].items()])
    (test_.OUT / "TABLES.md").write_text("\n".join(lines))
    print("\n".join(lines))
