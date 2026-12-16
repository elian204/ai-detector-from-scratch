#!/usr/bin/env python3
"""Stage B report: the 4B verdicts and the 0.6B verdicts, side by side.

No API call, no model, no training. Written and hashed before any stage-B verdict exists, so
what is reported is declared in advance. Reads

  results/grpo-pool-4b/judging/check1-verdicts.json     the 4B verdicts (the unchanged runner's output)
  results/grpo-pool-4b/judging/{primary-pairs,pairs,splits}.json   the frozen pairs and splits
  results/grpo-pool-tradeoff/{primary-pairs,check1-verdicts}.json  the stored 0.6B primary verdicts

and writes `stage-b-report.json` next to the 4B verdicts.

For every set and split, per judge: high-side wins / losses / ties, the win rate among decided pairs
with an exact Wilson 95% interval, the length control (the same numbers split by whether the high
answer is the longer or the shorter one), and the mean word difference; each under the documented
reading of the letters and the strict reading. All percentages are computed from the counts.

  4B sets     primary (the 59; the decision rule), fallback (the runner's `secondary_z` row holds it),
              and primary + fallback pooled as a second line.
  4B splits   the declared splits of the primary set (splits.json).
  0.6B        the stored primary verdicts, read through the same split definitions. The same-layout
              and different-layout splits are labelled POST HOC for the 0.6B: they were defined after
              its verdicts were seen. No new call is made for them.

Before anything is tallied the report checks provenance: every frozen file, pool input and historical 0.6B
input must still hash to the stage-B freeze; the verdict file must record that freeze's file hashes and
runner; every primary and fallback pair must have exactly one verdict per judge, with an outcome that is
x, y or tie; the splits must have exactly the declared names. Anything else stops the report. The JSON
stores unrounded rates and Wilson bounds for every tally, length subdivisions included.

The decision rule is applied to the 4B primary set only, to each judge separately and then combined
(both judges must give the same label), exactly as in the 0.6B plan.
"""

import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
STAGE_DIR = PROJECT_DIR / "results" / "grpo-pool-4b" / "judging"
OLD_DIR = PROJECT_DIR / "results" / "grpo-pool-tradeoff"
SCRIPTS = PROJECT_DIR / "scripts"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def exact_wilson(wins, n, z=1.96):
    if n == 0:
        return (None, None)
    p = wins / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (centre - half, centre + half)


def classify(wins, decided):
    """The pre-registered rule on exact numbers: >= 45% no meaningful penalty; <= 35% with the
    Wilson upper bound under 50% a penalty; otherwise inconclusive."""
    if decided == 0:
        return "inconclusive"
    rate = wins / decided
    if rate >= 0.45:
        return "no meaningful penalty"
    if rate <= 0.35 and exact_wilson(wins, decided)[1] < 0.5:
        return "penalty"
    return "inconclusive"


def combine(labels):
    unique = set(labels)
    return unique.pop() if len(unique) == 1 else "inconclusive (judges differ)"


def pct(x):
    return f"{100 * x:.1f}%"


def cell(tally):
    """'wins/losses/ties, rate [low, high]' from a tally_set result, computed from the counts."""
    decided = tally["high_wins"] + tally["low_wins"]
    counts = f"{tally['high_wins']}/{tally['low_wins']}/{tally['ties']}"
    if decided == 0:
        return f"{counts}, n/a"
    low, high = exact_wilson(tally["high_wins"], decided)
    return f"{counts}, {pct(tally['high_wins'] / decided)} [{pct(low)}, {pct(high)}]"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


OUTCOMES = {"x", "y", "tie"}
INPUTS = ("results/grpo-pool-4b/pool.jsonl", "results/grpo-pool-4b/pool-scores.jsonl")
HISTORICAL = ("results/grpo-pool-tradeoff/primary-pairs.json", "results/grpo-pool-tradeoff/check1-verdicts.json")
RUNNER = SCRIPTS / "21_pool-tradeoff" / "judge_pairs.py"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verdict_index(path):
    """(pair id, judge) -> verdict row; a duplicate key or an outcome that is not x, y or tie stops the report."""
    index = {}
    for r in read(path)["verdicts"]:
        key = (r["pair_id"], r["model"])
        if key in index:
            raise SystemExit(f"{path}: duplicate verdict for {key}")
        for field in ("outcome", "strict_outcome"):
            if r[field] not in OUTCOMES:
                raise SystemExit(f"{path}: {key} has {field} {r[field]!r}, which is not x, y or tie")
        index[key] = r
    return index


def verify_provenance(stage_dir=STAGE_DIR, root=PROJECT_DIR, inputs=INPUTS, historical=HISTORICAL, runner_path=RUNNER):
    """Everything the report reads must be what the stage-B freeze pinned, and the verdicts must come from that freeze."""
    manifest = read(stage_dir / "freeze.json")
    if set(manifest["inputs_sha256"]) != set(inputs) or set(manifest["historical_inputs_sha256"]) != set(historical):
        raise SystemExit("the freeze does not pin exactly the expected pool and historical inputs")
    if sha(runner_path) != manifest["runner_sha256"]:
        raise SystemExit("the runner the report imports is not the one in the stage-B freeze")
    for name, expected in manifest["sha256"].items():
        if sha(stage_dir / name) != expected:
            raise SystemExit(f"{name} no longer matches the stage-B freeze")
    for group in ("inputs_sha256", "historical_inputs_sha256"):
        for rel, expected in manifest[group].items():
            if sha(Path(root) / rel) != expected:
                raise SystemExit(f"{rel} no longer matches the stage-B freeze")
    verdicts = read(stage_dir / "check1-verdicts.json")
    if verdicts["frozen_sha256"] != manifest["sha256"] or verdicts["runner_sha256"] != manifest["runner_sha256"]:
        raise SystemExit("the verdict file was not produced under the stage-B freeze")
    return manifest


def check_coverage(index, pair_ids, models, exact=True):
    """Every pair has one verdict per judge. `exact` also rejects verdicts for other pairs; the stored 0.6B
    file holds the old secondary pairs as well, so for it only the primary pairs' coverage is required."""
    expected = {(pid, m) for pid in pair_ids for m in models}
    missing, unexpected = expected - set(index), set(index) - expected
    if missing or (exact and unexpected):
        raise SystemExit(f"verdict coverage mismatch: {len(missing)} missing, {len(unexpected)} unexpected")


def members(pairs, ids, selection):
    wanted = set(ids)
    return [(p, p["high_by_selection"][selection]) for p in pairs if p["pair_id"] in wanted]


def with_exact(value):
    """Add unrounded rates and Wilson bounds next to every counts dict, however deeply nested."""
    if isinstance(value, dict):
        out = {k: with_exact(v) for k, v in value.items()}
        if {"high_wins", "low_wins"} <= set(value):
            decided = value["high_wins"] + value["low_wins"]
            out["win_rate_exact"] = value["high_wins"] / decided if decided else None
            out["wilson_95_exact"] = list(exact_wilson(value["high_wins"], decided))
        return out
    return value


def tallies(runner, member_list, index, models):
    out = {}
    for model in models:
        for reading, field in (("documented", "outcome"), ("strict", "strict_outcome")):
            out[f"{model}|{reading}"] = with_exact(runner.tally_set(member_list, lambda p, m=model, f=field: index[(p["pair_id"], m)][f]))
    return out


def build_report(stage_dir=STAGE_DIR, old_dir=OLD_DIR, root=PROJECT_DIR, check_provenance=True, inputs=INPUTS, historical=HISTORICAL):
    if check_provenance:
        verify_provenance(stage_dir, root, inputs, historical)
    runner = load(SCRIPTS / "21_pool-tradeoff" / "judge_pairs.py", "judge_pairs")
    prep = load(SCRIPTS / "22_larger-base" / "prepare_stage_b.py", "prepare_stage_b")
    models = list(runner.CHECK1_JUDGES)

    primary = read(stage_dir / "primary-pairs.json")
    fallback = read(stage_dir / "pairs.json")
    splits = read(stage_dir / "splits.json")
    if set(splits["pair_ids"]) != set(prep.SPLIT_DEFINITIONS):
        raise SystemExit("the split names are not exactly the declared ones")
    index = verdict_index(stage_dir / "check1-verdicts.json")
    check_coverage(index, [p["pair_id"] for p in primary + fallback], models)
    stage_verdicts = read(stage_dir / "check1-verdicts.json")

    four_b = {}
    primary_members = members(primary, [p["pair_id"] for p in primary], "primary")
    fallback_members = members(fallback, [p["pair_id"] for p in fallback], "z")
    four_b["primary"] = tallies(runner, primary_members, index, models)
    four_b["fallback"] = tallies(runner, fallback_members, index, models)
    four_b["primary_plus_fallback"] = tallies(runner, primary_members + fallback_members, index, models)
    for name, ids in splits["pair_ids"].items():
        four_b[name] = tallies(runner, members(primary, ids, "primary"), index, models)

    old_primary = read(old_dir / "primary-pairs.json")
    old_index = verdict_index(old_dir / "check1-verdicts.json")
    check_coverage(old_index, [p["pair_id"] for p in old_primary], models, exact=False)  # it also holds the old secondary pairs
    old_splits = prep.split_members(old_primary)
    old = {"primary": tallies(runner, members(old_primary, [p["pair_id"] for p in old_primary], "primary"), old_index, models)}
    for name, ids in old_splits.items():
        old[name] = tallies(runner, members(old_primary, ids, "primary"), old_index, models)

    decision = {}
    for model in models:
        t = four_b["primary"][f"{model}|documented"]
        decided = t["high_wins"] + t["low_wins"]
        runner_label = stage_verdicts["primary_decision_rule"][model]["label"]
        decision[model] = {
            "high_wins": t["high_wins"], "decided": decided,
            "label_from_exact_numbers": classify(t["high_wins"], decided),
            "label_the_runner_printed": runner_label,
        }
    decision["combined"] = combine([decision[m]["label_from_exact_numbers"] for m in models])
    decision["the_two_labelings_agree"] = all(
        decision[m]["label_from_exact_numbers"] == decision[m]["label_the_runner_printed"] for m in models
    )
    if not decision["the_two_labelings_agree"]:
        raise SystemExit(f"the report's decision labels disagree with the runner's: {json.dumps(decision)}")
    return {
        "models": models,
        "sizes_4b": {name: len(t_ids) for name, t_ids in splits["pair_ids"].items()} | {
            "primary": len(primary), "fallback": len(fallback), "primary_plus_fallback": len(primary) + len(fallback)
        },
        "sizes_0_6b": {name: len(ids) for name, ids in old_splits.items()} | {"primary": len(old_primary)},
        "decision_rule_4b_primary": decision,
        "tallies_4b": four_b,
        "tallies_0_6b": old,
        "post_hoc_for_0_6b": ["same_layout", "both_single_block", "both_multi_line", "different_layout",
                              "high_single_vs_low_multi", "high_multi_vs_low_single"],
        "model_ids_4b": stage_verdicts["model_ids"],
        "cost_usd_4b": {"spent_this_run": stage_verdicts["spent_usd_this_run"], "total_under_the_cap": stage_verdicts["total_spent_usd_under_the_cap"]},
    }


SIDE_BY_SIDE_ROWS = (
    ("primary", "primary (the decision rule)"),
    ("high_longer", "high answer longer"),
    ("high_shorter", "high answer shorter"),
    ("same_layout", "same layout (0.6B: post hoc)"),
    ("both_single_block", "  of which both single-block (0.6B: post hoc)"),
    ("both_multi_line", "  of which both multi-line (0.6B: post hoc)"),
    ("different_layout", "different layout (0.6B: post hoc)"),
    ("high_single_vs_low_multi", "  of which high single-block vs low multi-line (0.6B: post hoc)"),
    ("high_multi_vs_low_single", "  of which high multi-line vs low single-block (0.6B: post hoc)"),
    ("no_bold", "no markdown bold"),
    ("clean_contrast", "clean contrast"),
    ("high_passes_distilbert", "high passes DistilBERT"),
)
FOUR_B_ONLY_ROWS = (("fallback", "fallback set (4B only)"), ("primary_plus_fallback", "primary + fallback pooled (4B only)"))


def side_by_side(report):
    models = report["models"]
    lines = ["| set | " + " | ".join(f"0.6B {m}" for m in models) + " | " + " | ".join(f"4B {m}" for m in models) + " |",
             "| --- | " + " | ".join(["---"] * (2 * len(models))) + " |"]
    for key, label in SIDE_BY_SIDE_ROWS:
        old_n, new_n = report["sizes_0_6b"].get(key), report["sizes_4b"].get(key)
        cells = [f"{old_n} pairs: {cell(report['tallies_0_6b'][key][f'{m}|documented'])}" for m in models]
        cells += [f"{new_n} pairs: {cell(report['tallies_4b'][key][f'{m}|documented'])}" for m in models]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    for key, label in FOUR_B_ONLY_ROWS:
        cells = ["n/a"] * len(models)
        cells += [f"{report['sizes_4b'][key]} pairs: {cell(report['tallies_4b'][key][f'{m}|documented'])}" for m in models]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    report = build_report()
    (STAGE_DIR / "stage-b-report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("cells are high-side wins/losses/ties, then the win rate among decided pairs with an exact Wilson 95% interval\n")
    print(side_by_side(report))
    print("\ndecision rule, 4B primary:", json.dumps(report["decision_rule_4b_primary"], indent=1))
    print("cost:", report["cost_usd_4b"], "| model ids:", {k: v["differs_from_october"] for k, v in report["model_ids_4b"].items()})


if __name__ == "__main__":
    main()
