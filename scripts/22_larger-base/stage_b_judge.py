#!/usr/bin/env python3
"""Run the 0.6B check's runner, unchanged, on the 4B pairs.

`scripts/21_pool-tradeoff/judge_pairs.py` is the runner that judged the 0.6B pairs. It is not
edited here: this wrapper imports it as a library and changes only where it looks and how much
it may spend, by setting the module's own path and cap constants:

  OUT_DIR, FREEZE_FILE, FROZEN_FILES, EXPECTED_INPUTS   the stage-B folder, its freeze, its inputs
  DEFAULT_CACHE_DIR, DEFAULT_LEDGER                     a cache and a spend ledger of its own
  HARD_CAP_USD                                          4.50

The cap matters: the runner counts every paid call in its ledger toward the cap, so the 0.6B
ledger ($7.21 already spent) must not be shared with this run. The hard cap for the stage is $5.
The runner enforces its cap on reservations: each call reserves a worst-case cost (about $0.04 to
$0.07 for these pairs) before it is made, and the runner stops when the ledger total plus a
reservation would pass its limit. A settled charge can differ from its reservation (the token
estimate has a fixed overhead, and some failed requests are assumed unbilled), and the runner
establishes no bound on that difference, so it is given $4.50, a margin of $0.50: about seven of
the largest reservations. At most four workers are allowed, so at most four reservations are in
flight. The projected spend is well under $4.50.

Credentials are the ones the 0.6B run used: the runner reads them only from the key file
(`~/.config/grpo-judges.env`, or `--env-file`), not from exported variables. Only the folder,
ledger, cache and cap are separate.

Before the runner is even imported (importing runs its top-level code), the wrapper checks that

  * it is the wrapper recorded in the stage-B freeze (its own SHA-256);
  * the runner is byte-identical to the runner recorded in the 0.6B freeze, so "the same
    runner" is a fact about the file and not a claim;
  * the stage-B freeze exists and pins exactly the expected input files (the runner then checks
    the pair lists, the plan, the splits, the pool files and its own hash).

Flags are validated before the runner is loaded: one to four workers and a finite positive
spending limit. The effective cap is printed. The runner is executed from the exact bytes that were
hashed (not read a second time), without writing bytecode, and the process's `sys.argv` is restored
afterwards.

Only check 1 can be run (there is no item 2 here), with `--dry-run`, `--workers`, `--max-usd`
and `--env-file`. A dry run prints the pair counts and the projected cost and writes nothing.
"""

import argparse
import hashlib
import importlib.util
import json
import math
import sys
import types
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
RUNNER_PATH = PROJECT_DIR / "scripts" / "21_pool-tradeoff" / "judge_pairs.py"
WRAPPER_PATH = Path(__file__).resolve()
OLD_FREEZE = PROJECT_DIR / "results" / "grpo-pool-tradeoff" / "freeze.json"
STAGE_DIR = PROJECT_DIR / "results" / "grpo-pool-4b" / "judging"
CACHE_DIR = Path.home() / ".cache" / "grpo-pool-4b"
CAP_USD = 5.0  # the hard cap for the stage
ENFORCED_CAP_USD = 4.5  # what the runner is given, so reservation slack cannot reach $5
MAX_WORKERS = 4  # at most this many reservations are in flight
FROZEN_FILES = ("pairs.json", "primary-pairs.json", "PLAN.md", "splits.json")
INPUTS = ("results/grpo-pool-4b/pool.jsonl", "results/grpo-pool-4b/pool-scores.jsonl")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_runner(path=RUNNER_PATH, expected_sha256=None):
    """Execute the runner as a library, from the exact bytes read here. Importing writes nothing.

    If `expected_sha256` is given, the bytes that are executed must hash to it, so there is no gap
    between checking the file and running it.
    """
    source = Path(path).read_bytes()
    if expected_sha256 is not None and hashlib.sha256(source).hexdigest() != expected_sha256:
        sys.exit("the runner changed between the check and the load; refusing to run")
    module = types.ModuleType("judge_pairs")
    module.__file__ = str(Path(path).resolve())
    sys.modules["judge_pairs"] = module
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    return module


def configure(runner, stage_dir=STAGE_DIR, cache_dir=CACHE_DIR, cap=ENFORCED_CAP_USD, inputs=INPUTS):
    """Point the unchanged runner at the stage-B folder, a separate ledger, and the enforced cap."""
    runner.OUT_DIR = stage_dir
    runner.FREEZE_FILE = stage_dir / "freeze.json"
    runner.FROZEN_FILES = FROZEN_FILES
    runner.EXPECTED_INPUTS = tuple(inputs)
    runner.DEFAULT_CACHE_DIR = cache_dir
    runner.DEFAULT_LEDGER = cache_dir / "ledger.jsonl"
    runner.HARD_CAP_USD = cap


def verify_wrapper(stage_dir=STAGE_DIR, old_freeze=OLD_FREEZE, runner_path=RUNNER_PATH, wrapper_path=WRAPPER_PATH, inputs=INPUTS):
    """Refuse to run unless this wrapper and this runner are the frozen ones."""
    freeze_file = stage_dir / "freeze.json"
    if not freeze_file.is_file():
        sys.exit(f"{freeze_file} is missing; freeze the plan before any run")
    manifest = json.loads(freeze_file.read_text(encoding="utf-8"))
    wrapper = sha256(wrapper_path)
    if manifest.get("wrapper_sha256") != wrapper:
        sys.exit(f"this wrapper ({wrapper[:12]}) is not the one in the freeze ({str(manifest.get('wrapper_sha256'))[:12]}); refusing to run")
    runner = sha256(runner_path)
    old_runner = json.loads(Path(old_freeze).read_text(encoding="utf-8"))["runner_sha256"]
    if runner != old_runner:
        sys.exit(f"the runner ({runner[:12]}) is not the runner of the 0.6B freeze ({old_runner[:12]}); refusing to run")
    if manifest.get("runner_sha256") != runner:
        sys.exit("the runner differs from the one recorded in the stage-B freeze; refusing to run")
    if set(manifest.get("inputs_sha256", {})) != set(inputs):
        sys.exit("the stage-B freeze does not pin exactly the expected input files; refusing to run")
    return manifest


def pair_counts(stage_dir=STAGE_DIR):
    primary = json.loads((stage_dir / "primary-pairs.json").read_text(encoding="utf-8"))
    fallback = json.loads((stage_dir / "pairs.json").read_text(encoding="utf-8"))
    return {
        "primary_pairs": len(primary),
        "fallback_pairs": len(fallback),
        "distinct_pairs_to_judge": len({p["pair_id"] for p in primary} | {p["pair_id"] for p in fallback}),
    }


def main(argv=None, runner=None, stage_dir=STAGE_DIR, cache_dir=CACHE_DIR, old_freeze=OLD_FREEZE, wrapper_path=WRAPPER_PATH, inputs=INPUTS, runner_path=RUNNER_PATH):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dry-run", action="store_true", help="print the pair counts and the projected cost; write nothing")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-usd", type=float, default=ENFORCED_CAP_USD, help=f"may lower the ${ENFORCED_CAP_USD} enforced cap, never raise it")
    parser.add_argument("--env-file", type=Path, default=None)
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= MAX_WORKERS:
        sys.exit(f"--workers must be between 1 and {MAX_WORKERS}")
    if not (math.isfinite(args.max_usd) and args.max_usd > 0):
        sys.exit("--max-usd must be a finite positive number")
    effective_cap = min(args.max_usd, ENFORCED_CAP_USD)

    manifest = verify_wrapper(stage_dir, old_freeze, runner_path, wrapper_path, inputs)  # before the runner's top-level code runs
    runner = runner or load_runner(runner_path, manifest["runner_sha256"])
    configure(runner, stage_dir, cache_dir, inputs=inputs)
    print(json.dumps({"stage_b_pair_counts": pair_counts(stage_dir), "hard_cap_usd": CAP_USD, "effective_cap_usd": effective_cap}), flush=True)

    forwarded = ["judge_pairs.py", "check1", "--workers", str(args.workers), "--max-usd", str(effective_cap)]
    if args.dry_run:
        forwarded.append("--dry-run")
    if args.env_file is not None:
        forwarded += ["--env-file", str(args.env_file)]
    saved_argv = sys.argv
    sys.argv = forwarded
    try:
        runner.main()
    finally:
        sys.argv = saved_argv


if __name__ == "__main__":
    main()
