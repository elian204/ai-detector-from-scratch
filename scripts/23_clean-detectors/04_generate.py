#!/usr/bin/env python3
"""Batched sampling from a local model. Input and output are JSONL; finished ids are skipped.

fp16 is the default because these GPUs emulate bfloat16 at about a third of the speed. The first
rows of the run were sampled in bf16; every row records its dtype.
"""

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--shard", default="0/1", help="K/N; shard K > 0 writes to <out stem>.sK.jsonl")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.prompts.open()]
    shard, shards = map(int, args.shard.split("/"))
    done = set()
    for path in args.out.parent.glob(args.out.stem + "*.jsonl"):
        done |= {json.loads(line)["id"] for line in path.read_text().split("\n") if line.endswith("}")}
    rows = [r for i, r in enumerate(rows) if i % shards == shard and r["id"] not in done]
    if shard:
        args.out = args.out.with_suffix(f".s{shard}.jsonl")
    if not rows:
        print("nothing to do")
        return
    (model_name,) = {r["model"] for r in rows}
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=getattr(torch, args.dtype)).to("cuda").eval()
    stops = {tok.eos_token_id, model.config.eos_token_id if isinstance(model.config.eos_token_id, int) else tok.eos_token_id}
    groups = defaultdict(list)
    for r in rows:
        groups[(r["temperature"], r["top_p"], r["max_new_tokens"])].append(r)
    started, n = time.time(), 0
    for (temperature, top_p, budget), members in sorted(groups.items()):
        members.sort(key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())
        for i in range(0, len(members), args.batch_size):
            batch = members[i : i + args.batch_size]
            texts = [tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True)
                     if r["chat"] else r["prompt"] for r in batch]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=not batch[0]["chat"]).to("cuda")
            enc.pop("token_type_ids", None)
            torch.manual_seed(int(hashlib.sha256(batch[0]["id"].encode()).hexdigest()[:7], 16))
            with torch.inference_mode():
                out = model.generate(**enc, do_sample=True, temperature=temperature, top_p=top_p, top_k=0,
                                     max_new_tokens=budget, eos_token_id=sorted(stops), pad_token_id=tok.pad_token_id)
            with args.out.open("a") as f:
                for r, ids in zip(batch, out[:, enc["input_ids"].shape[1]:].tolist()):
                    cut = next((k for k, t in enumerate(ids) if t in stops), len(ids))
                    f.write(json.dumps({**r, "text": tok.decode(ids[:cut], skip_special_tokens=True).strip(),
                                        "gen_tokens": cut, "hit_cap": cut == len(ids) and cut >= budget, "dtype": args.dtype}, ensure_ascii=False) + "\n")
            n += len(batch)
            print(f"{n}/{len(rows)} {time.time() - started:.0f}s peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)


if __name__ == "__main__":
    main()
