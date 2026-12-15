#!/usr/bin/env python3
"""Hash the pair lists, the plan, the inputs and the runner into `freeze.json`.

No API call. Run this once, commit the result, and only then run
`judge_pairs.py`, which refuses to start unless everything listed here still has
its frozen hash, including the runner itself.

A freeze can be redone only while no paid call and no verdict exists. It refuses
to overwrite an existing manifest unless `--replace` is given, and it refuses
outright once the spend ledger has any entry or a verdict file exists, so a
freeze cannot be moved after results have been seen.
"""

import argparse
import datetime
import fcntl
import hashlib
import json
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
OUT_DIR = PROJECT_DIR / "results" / "grpo-pool-tradeoff"
LEDGER = Path.home() / ".cache" / "grpo-pool-tradeoff" / "ledger.jsonl"
FROZEN = ("pairs.json", "primary-pairs.json", "PLAN.md")
INPUTS = (
    "results/grpo-pool-tradeoff/pool-scores.json",
    "results/grpo-length-200-floor-w03/eval-step-0020.jsonl",
    "results/grpo-length-200-rank-t1/eval-step-0040.jsonl",
)
RUNNER = Path(__file__).resolve().parent / "judge_pairs.py"
OTHER_SCRIPTS = ("score_pools.py", "stage1_prepare.py", "freeze_plan.py")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--replace", action="store_true", help="overwrite an existing freeze.json")
    args = parser.parse_args(argv)

    # A judge process holds this lock for its whole run; freezing must not overlap it.
    handle = None
    if LEDGER.parent.exists():
        handle = open(LEDGER.with_suffix(".lock"), "w")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("a judge process is running against the ledger; freeze only while none is")

    for name in ("check1-verdicts.json", "item2-sonnet-vs-opus.json"):
        if (OUT_DIR / name).exists():
            sys.exit(f"{name} exists: results have been seen, so the freeze cannot be redone")
    if LEDGER.exists() and LEDGER.stat().st_size > 0:
        sys.exit(f"{LEDGER} has entries: paid calls have been made, so the freeze cannot be redone")
    if (OUT_DIR / "freeze.json").exists() and not args.replace:
        sys.exit("freeze.json already exists; pass --replace to redo it (only possible before any paid call)")

    manifest = {
        "frozen_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "sha256": {name: sha(OUT_DIR / name) for name in FROZEN},
        "inputs_sha256": {path: sha(PROJECT_DIR / path) for path in INPUTS},
        "runner_sha256": sha(RUNNER),
        "other_scripts_sha256_for_the_record": {
            name: sha(RUNNER.parent / name) for name in OTHER_SCRIPTS
        },
    }
    (OUT_DIR / "freeze.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
