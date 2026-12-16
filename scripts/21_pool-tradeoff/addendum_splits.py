#!/usr/bin/env python3
"""The two descriptive splits of the primary set declared in ADDENDUM.md.

  declare   Write `addendum-splits.json`: the exact pair ids in each split, from
            `primary-pairs.json` and its stored scores. No judge, no network.
  report    Read `check1-verdicts.json` and report the same numbers per judge
            that the primary set gets (wins, losses, ties, win rate among decided
            pairs with a Wilson 95% interval, the length control, the mean word
            difference). Writes `addendum-splits-report.json`.

This file is separate from `judge_pairs.py` on purpose: the runner is pinned in
`freeze.json`, so the splits are computed after the fact from the verdicts and
use the runner's own counting functions unchanged. Neither split feeds the
decision rule in PLAN.md and no label is assigned to them.

Definitions (fixed here, before any verdict exists):
  no_bold          neither answer of the pair contains the two characters `**`.
                   Counting paired `**...**` or `__...__` instead gives the same set.
  clean_contrast   the high answer passes raw z (z > 0), flattened z (> 0) and
                   DistilBERT (P(human) > 0.5), and the low answer fails all three
                   (z <= 0, flattened z <= 0, DistilBERT <= 0.5).
"""

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
OUT_DIR = PROJECT_DIR / "results" / "grpo-pool-tradeoff"
SPLITS_FILE = OUT_DIR / "addendum-splits.json"
REPORT_FILE = OUT_DIR / "addendum-splits-report.json"


def load_runner():
    """Import judge_pairs.py as a library. Importing does not change the file."""
    spec = importlib.util.spec_from_file_location("judge_pairs", Path(__file__).resolve().parent / "judge_pairs.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["judge_pairs"] = module
    spec.loader.exec_module(module)
    return module


def high_low_texts(pair):
    high = pair["high_by_selection"]["primary"]
    if high == pair["a_index"]:
        return pair["a_text"], pair["b_text"]
    return pair["b_text"], pair["a_text"]


def has_markdown_bold(text):
    return "**" in text


def in_no_bold(pair):
    return not any(has_markdown_bold(text) for text in high_low_texts(pair))


def in_clean_contrast(pair):
    high, low = pair["scores"]["high"], pair["scores"]["low"]
    high_passes_all = high["z"] > 0 and high["z_flat"] > 0 and high["dbert"] > 0.5
    low_fails_all = low["z"] <= 0 and low["z_flat"] <= 0 and low["dbert"] <= 0.5
    return high_passes_all and low_fails_all


SPLITS = {"no_bold": in_no_bold, "clean_contrast": in_clean_contrast}


def declare():
    pairs = json.loads((OUT_DIR / "primary-pairs.json").read_text(encoding="utf-8"))
    members = {name: sorted(p["pair_id"] for p in pairs if test(p)) for name, test in SPLITS.items()}
    declared = {
        "primary_pairs": len(pairs),
        "definitions": {
            "no_bold": "neither answer of the pair contains the two characters '**'",
            "clean_contrast": (
                "the high answer has z > 0, flattened z > 0 and DistilBERT > 0.5; "
                "the low answer has z <= 0, flattened z <= 0 and DistilBERT <= 0.5"
            ),
        },
        "sizes": {name: len(ids) for name, ids in members.items()},
        "in_both": len(set(members["no_bold"]) & set(members["clean_contrast"])),
        "pair_ids": members,
    }
    blob = json.dumps(declared, indent=1)
    SPLITS_FILE.write_text(blob, encoding="utf-8")
    digest = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    print(json.dumps({k: declared[k] for k in ("primary_pairs", "sizes", "in_both")}, indent=1))
    print("addendum-splits.json sha256:", digest)
    return declared, digest


def report():
    judge = load_runner()
    declared = json.loads(SPLITS_FILE.read_text(encoding="utf-8"))
    pairs = {p["pair_id"]: p for p in json.loads((OUT_DIR / "primary-pairs.json").read_text(encoding="utf-8"))}
    verdicts = json.loads((OUT_DIR / "check1-verdicts.json").read_text(encoding="utf-8"))
    by_key = {(r["pair_id"], r["model"]): r for r in verdicts["verdicts"]}
    models = list(judge.CHECK1_JUDGES)

    def members(ids):
        return [(pairs[i], pairs[i]["high_by_selection"]["primary"]) for i in ids]

    table = {}
    for name in ("all_primary", "no_bold", "clean_contrast"):
        ids = sorted(pairs) if name == "all_primary" else declared["pair_ids"][name]
        for model in models:
            for reading, field in (("documented", "outcome"), ("strict", "strict_outcome")):
                table[f"{name}|{model}|{reading}"] = judge.tally_set(
                    members(ids), lambda p, m=model, f=field: by_key[(p["pair_id"], m)][f]
                )
    out = {
        "note": "descriptive splits of the primary set; no decision-rule label is assigned",
        "sizes": declared["sizes"],
        "table": table,
    }
    REPORT_FILE.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({"sizes": out["sizes"], "documented": {k: v for k, v in table.items() if k.endswith("|documented")}}, indent=1))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("mode", choices=("declare", "report"))
    args = parser.parse_args()
    declare() if args.mode == "declare" else report()


if __name__ == "__main__":
    main()
