#!/usr/bin/env python3
"""Hash the stage-B pair lists, plan, splits, inputs, runner and wrapper into `freeze.json`.

No API call. Run once, commit, and only then run `stage_b_judge.py`.

Before hashing, every declaration is rebuilt from the scored 4B pool (primary pairs, fallback pairs,
splits and their sizes) and must equal the files on disk exactly, so an unknown or duplicated pair id,
a reserved split name, or a stale split cannot be frozen.

Pinned (enforced when the judges run, or when the report is built):
  pairs.json, primary-pairs.json, PLAN.md, splits.json     the frozen files
  the 4B pool and its scores                                 the inputs they came from
  the runner (`judge_pairs.py`)                              byte-identical to the 0.6B runner
  the wrapper (`stage_b_judge.py`)                           checked by the wrapper itself
  the 0.6B primary pairs and stored verdicts                 the historical inputs the report reads
Recorded for the record only: the preparation, freeze and report scripts.

A freeze can be redone only while no paid call and no verdict exists. It refuses to overwrite
an existing manifest unless `--replace` is given, refuses once the stage-B spend ledger has an
entry or a verdict file exists, refuses while a judge process holds the ledger lock, and
refuses to freeze at all unless the runner is the one recorded in the 0.6B freeze.
"""

import argparse
import datetime
import fcntl
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
SCRIPTS = Path(__file__).resolve().parent
STAGE_DIR = PROJECT_DIR / "results" / "grpo-pool-4b" / "judging"
OLD_FREEZE = PROJECT_DIR / "results" / "grpo-pool-tradeoff" / "freeze.json"
LEDGER = Path.home() / ".cache" / "grpo-pool-4b" / "ledger.jsonl"
FROZEN = ("pairs.json", "primary-pairs.json", "PLAN.md", "splits.json")
INPUTS = ("results/grpo-pool-4b/pool.jsonl", "results/grpo-pool-4b/pool-scores.jsonl")
RUNNER = PROJECT_DIR / "scripts" / "21_pool-tradeoff" / "judge_pairs.py"
WRAPPER = SCRIPTS / "stage_b_judge.py"
HISTORICAL = ("results/grpo-pool-tradeoff/primary-pairs.json", "results/grpo-pool-tradeoff/check1-verdicts.json")
POOL_SCORES = PROJECT_DIR / "results" / "grpo-pool-4b" / "pool-scores.jsonl"
CANDIDATE = PROJECT_DIR / "results" / "grpo-pool-4b" / "candidate-primary-pairs.json"
RECORD_ONLY = ("prepare_stage_b.py", "freeze_stage_b.py", "stage_b_report.py")
RECORD_ONLY_ELSEWHERE = (PROJECT_DIR / "scripts" / "21_pool-tradeoff" / "stage1_prepare.py", PROJECT_DIR / "scripts" / "21_pool-tradeoff" / "addendum_splits.py")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_prepare():
    spec = importlib.util.spec_from_file_location("prepare_stage_b", SCRIPTS / "prepare_stage_b.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["prepare_stage_b"] = module
    spec.loader.exec_module(module)
    return module


def check_declarations(stage_dir=STAGE_DIR, pool_scores=POOL_SCORES, candidate=CANDIDATE):
    """The files on disk must equal what the scored pool gives, field for field."""
    prep = load_prepare()
    primary, fallback, declared = prep.expected_declarations(pool_scores, candidate)
    roundtrip = lambda value: json.loads(json.dumps(value, ensure_ascii=False))  # noqa: E731
    for name, expected in (("primary-pairs.json", primary), ("pairs.json", fallback), ("splits.json", declared)):
        if json.loads((stage_dir / name).read_text(encoding="utf-8")) != roundtrip(expected):
            sys.exit(f"{name} differs from what the scored pool gives; rerun prepare_stage_b.py (before any paid call)")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--replace", action="store_true", help="overwrite an existing freeze.json")
    args = parser.parse_args(argv)

    LEDGER.parent.mkdir(parents=True, exist_ok=True)  # so the lock below always applies
    handle = open(LEDGER.with_suffix(".lock"), "w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("a judge process is running against the stage-B ledger; freeze only while none is")
    if (STAGE_DIR / "check1-verdicts.json").exists():
        sys.exit("check1-verdicts.json exists: results have been seen, so the freeze cannot be redone")
    if LEDGER.exists() and LEDGER.stat().st_size > 0:
        sys.exit(f"{LEDGER} has entries: paid calls have been made, so the freeze cannot be redone")
    if (STAGE_DIR / "freeze.json").exists() and not args.replace:
        sys.exit("freeze.json already exists; pass --replace to redo it (only possible before any paid call)")
    old_runner = json.loads(OLD_FREEZE.read_text(encoding="utf-8"))["runner_sha256"]
    if sha(RUNNER) != old_runner:
        sys.exit("the runner is not byte-identical to the runner recorded in the 0.6B freeze; refusing to freeze")

    check_declarations(STAGE_DIR, POOL_SCORES, CANDIDATE)
    manifest = {
        "frozen_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "sha256": {name: sha(STAGE_DIR / name) for name in FROZEN},
        "inputs_sha256": {path: sha(PROJECT_DIR / path) for path in INPUTS},
        "historical_inputs_sha256": {path: sha(PROJECT_DIR / path) for path in HISTORICAL},
        "runner_sha256": sha(RUNNER),
        "runner_is_the_0_6b_runner": True,
        "wrapper_sha256": sha(WRAPPER),
        "other_scripts_sha256_for_the_record": {
            **{name: sha(SCRIPTS / name) for name in RECORD_ONLY if (SCRIPTS / name).exists()},
            **{path.name: sha(path) for path in RECORD_ONLY_ELSEWHERE},
        },
    }
    (STAGE_DIR / "freeze.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
