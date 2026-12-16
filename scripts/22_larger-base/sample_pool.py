#!/usr/bin/env python3
"""Sample a base-model pool: 8 answers per prompt, as the existing 200-word pools were.

No judge, no training. The existing pools (`results/grpo-length-200/{train,eval}-pool.jsonl`)
were drawn from the frozen `Qwen/Qwen3-0.6B-Base` with the stage-18 trainer's own
helpers: `render_prompt` with a 200-word target, `sample_responses_batched` with 8
rollouts in one batch, bf16, temperature 0.8, top-p 0.9, 700 new tokens, text decoded
without special tokens and stripped, `words = len(text.split())`. This script calls
those same helpers, unchanged, so only the model differs.

Prompts are the same 180 (`prompt_id` and `question` are read from the existing pools).

Two seeding modes:
  sequential   seed once, prompts in the stored order, as the original pool was built.
               Used to check that this script reproduces the stored 0.6B answers.
  per-prompt   seed = hash(seed, prompt_id) before each prompt, so a run can resume
               and does not depend on order. Used for the larger model, whose random
               stream could not match the original anyway.

Output rows have the same fields as the existing pools, plus `model`, `hit_cap` (the
answer used all 700 new tokens) and `prompt_seed`. The run is resumable: a prompt with
8 complete rows is skipped.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
TRAINER = PROJECT_DIR / "scripts" / "18_reinforcement-learning" / "05_train_grpo_human_writing.py"
POOL_DIR = PROJECT_DIR / "results" / "grpo-length-200"
TARGET_WORDS = 200
NUM_ROLLOUTS = 8
MAX_NEW_TOKENS = 700
TEMPERATURE = 0.8
TOP_P = 0.9
SEED = 42


def load_trainer():
    """Import the published trainer as a library; nothing in it is edited or run."""
    sys.path.insert(0, str(PROJECT_DIR / "src"))
    spec = importlib.util.spec_from_file_location("grpo_trainer", TRAINER)
    module = importlib.util.module_from_spec(spec)
    sys.modules["grpo_trainer"] = module
    spec.loader.exec_module(module)
    return module


def read_jsonl(path):
    """Rows of a JSONL file, strictly. Split on a newline byte only: str.splitlines() would
    also split on U+2028, U+2029 and U+0085, which can sit inside a valid JSON string."""
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(line.decode("utf-8")) for line in path.read_bytes().split(b"\n") if line.strip()]


def read_rows_tolerating_a_torn_tail(path):
    """(rows, needs_rewrite). A torn LAST line is dropped; a bad line anywhere else is an error."""
    path = Path(path)
    if not path.is_file():
        return [], False
    data = path.read_bytes()
    lines = data.split(b"\n")
    rows, needs_rewrite = [], bool(data) and not data.endswith(b"\n")
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line.decode("utf-8")))
        except ValueError:  # JSONDecodeError and UnicodeDecodeError are both ValueErrors
            if any(rest.strip() for rest in lines[number:]):
                raise SystemExit(f"{path}: line {number} is corrupt and is not the last line; refusing to guess what was lost")
            return rows, True  # a torn tail from a killed write
    return rows, needs_rewrite


def stored_prompts():
    """(prompt_id, question) for the 180 prompts, eval pool first, in stored order."""
    seen, prompts = set(), []
    for name in ("eval-pool.jsonl", "train-pool.jsonl"):
        for row in read_jsonl(POOL_DIR / name):
            if row["prompt_id"] not in seen:
                seen.add(row["prompt_id"])
                prompts.append((row["prompt_id"], row["question"]))
    return prompts


def load_resume(out_path, valid_row=lambda row: True):
    """Complete prompts already on disk, with the file cleaned to hold only those.

    A prompt counts only if its rows are exactly pool indexes 0..7, once each, and
    every row passes `valid_row` (the right model and the right per-prompt seed).
    A torn last line, a partial prompt, duplicate rows, rows from another model or
    seeding, or a missing final newline are dropped or repaired and the file is
    rewritten atomically, so a restart can never leave extra or stale rows behind.
    A corrupt line anywhere but the end stops the run: that is damage to report,
    not something to silently skip.
    """
    rows, needs_rewrite = read_rows_tolerating_a_torn_tail(out_path)
    by_prompt = {}
    for row in rows:
        by_prompt.setdefault(row["prompt_id"], []).append(row)
    complete = {
        pid: sorted(rs, key=lambda r: r["pool_index"])
        for pid, rs in by_prompt.items()
        if sorted(r["pool_index"] for r in rs) == list(range(NUM_ROLLOUTS)) and all(valid_row(r) for r in rs)
    }
    kept = [row for rs in complete.values() for row in rs]
    if needs_rewrite or len(kept) != len(rows):
        temporary = out_path.with_suffix(out_path.suffix + ".tmp")
        temporary.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
        temporary.replace(out_path)
    return complete


def select_prompts(prompts, limit, shard, shards):
    """The first `limit` prompts, then every `shards`-th starting at `shard`."""
    if not 0 <= shard < shards:
        raise SystemExit("--shard must be K/N with 0 <= K < N")
    return prompts[:limit][shard::shards]


def prompt_seed(seed, prompt_id):
    digest = hashlib.sha256(f"{seed}:{prompt_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % (2**31)


def sample_prompt(trainer, model, tokenizer, device, question):
    example = {"prompt": question, "target_words": TARGET_WORDS}
    rollouts = trainer.sample_responses_batched(
        model,
        tokenizer,
        trainer.render_prompt(example),
        device,
        NUM_ROLLOUTS,
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=TEMPERATURE,
        top_p=TOP_P,
    )
    return [
        {
            "text": r.text,
            "words": len(r.text.split()),
            "gen_tokens": int(r.token_ids.numel() - r.prompt_length),
        }
        for r in rollouts
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed-mode", choices=("sequential", "per-prompt"), default="per-prompt")
    parser.add_argument("--limit", type=int, default=None, help="only the first N prompts")
    parser.add_argument("--shard", default="0/1", help="K/N: take every Nth prompt starting at K (per-prompt seeding only)")
    parser.add_argument(
        "--compare",
        action="store_true",
        help="compare with the stored pool answers for the same prompts (use with the 0.6B model, sequential mode)",
    )
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    trainer = load_trainer()
    device = trainer.resolve_device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.eos_token_id is None:
        raise SystemExit("tokenizer has no EOS token")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    model.to(device)
    model.eval()

    shard, shards = (int(x) for x in args.shard.split("/"))
    if shards > 1 and args.seed_mode == "sequential":
        raise SystemExit("sequential seeding cannot be sharded")
    prompts = select_prompts(stored_prompts(), args.limit, shard, shards)
    stored = {}
    for name in ("eval-pool.jsonl", "train-pool.jsonl"):
        for row in read_jsonl(POOL_DIR / name):
            stored.setdefault(row["prompt_id"], {})[row["pool_index"]] = row

    args.out.parent.mkdir(parents=True, exist_ok=True)
    def valid_row(row):
        """Only rows made by this model and, in per-prompt mode, with that prompt's own seed."""
        if row.get("model") != args.model or row.get("seed") != SEED:
            return False
        return args.seed_mode != "per-prompt" or row.get("prompt_seed") == prompt_seed(SEED, row["prompt_id"])

    done = load_resume(args.out, valid_row)
    if args.seed_mode == "sequential":
        torch.manual_seed(SEED)
        if done:
            raise SystemExit("sequential mode cannot resume: its random stream depends on every earlier prompt")

    exact = total = 0
    started = time.time()
    for number, (prompt_id, question) in enumerate(prompts, start=1):
        if prompt_id in done:
            continue
        seed_used = SEED
        if args.seed_mode == "per-prompt":
            seed_used = prompt_seed(SEED, prompt_id)
            torch.manual_seed(seed_used)
        results = sample_prompt(trainer, model, tokenizer, device, question)
        rows = [
            {
                "prompt_id": prompt_id,
                "pool_index": index,
                "question": question,
                "text": result["text"],
                "words": result["words"],
                "gen_tokens": result["gen_tokens"],
                "seed": SEED,
                "prompt_seed": seed_used,
                "max_new_tokens": MAX_NEW_TOKENS,
                "temperature": TEMPERATURE,
                "top_p": TOP_P,
                "prompt_words": TARGET_WORDS,
                "model": args.model,
                "hit_cap": result["gen_tokens"] >= MAX_NEW_TOKENS,
            }
            for index, result in enumerate(results)
        ]
        with args.out.open("a", encoding="utf-8") as file:
            file.write("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))  # one write per prompt
            file.flush()
            os.fsync(file.fileno())
        line = f"[{number}/{len(prompts)}] {prompt_id} words {[r['words'] for r in rows]} " \
               f"elapsed {time.time() - started:.0f}s peak_gpu {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB"
        if args.compare:
            for row in rows:
                original = stored.get(prompt_id, {}).get(row["pool_index"])
                if original is not None:
                    total += 1
                    exact += original["text"] == row["text"]
            line += f" | identical to stored so far: {exact}/{total}"
        print(line, flush=True)
    if args.compare:
        print(f"COMPARE: {exact} of {total} answers identical to the stored pool", flush=True)


if __name__ == "__main__":
    main()
