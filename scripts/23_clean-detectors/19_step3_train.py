#!/usr/bin/env python3
"""Train the step 3 writer: LoRA on a Qwen3 base model, human answers only. No API, no detector, no judge.

test   the longest texts through full training steps, a validation pass, a save, a reload, a merge and sampling; memory, speed, largest value
train  up to three rounds; the validation loss after each round decides which one is kept. Resumes after a stop
merge  put the kept round into the base model, save it in float16 for sampling, and compare the validation loss

4B runs in float32. 8B runs in bfloat16 with its LoRA weights in float32. Training stops at the first loss or
gradient that is not finite. Weights stay in the data folder and are never released.
"""

import argparse
import hashlib
import importlib
import json
import math
import random
import sys
import time
from pathlib import Path

import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT / "src"), str(Path(__file__).parent)]
prompts_ = importlib.import_module("11_step2_prompts")
ROOT, jsonl = prompts_.ROOT, prompts_.jsonl
DATA, OUT = ROOT / "step3", PROJECT / "results/clean-detectors/step3"
PROMPT = "Question: {q}\n\nAnswer:"  # the answer follows after one space
DTYPE = {"4b": torch.float32, "8b": torch.bfloat16}
RANK, ALPHA, DROPOUT, RATE, BATCH, ROUNDS, SEED, WARMUP, CLIP = 16, 32, 0.05, 1e-4, 16, 3, 17, 0.03, 1.0
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
SAVE_EVERY = 40


def peft_():
    """peft, without its optional GPTQ support: the installed gptqmodel needs a package that is missing here, and peft stops on it for plain LoRA too."""
    import peft

    for name, module in list(sys.modules.items()):
        if name.startswith("peft") and hasattr(module, "is_gptqmodel_available"):
            module.is_gptqmodel_available = lambda: False
    return peft


def load_base(size, dtype, device="cuda"):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name, revision = prompts_.MODELS[size]
    return AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=dtype, attn_implementation="sdpa").to(device), AutoTokenizer.from_pretrained(name, revision=revision)


def load_rows(part, tok):
    """(prompt ids, answer ids with the end mark), cut at the same place as when the model answers later."""
    info = json.loads((OUT / "dataset.json").read_text())["parts"][part]
    path, out = DATA / f"{part}.jsonl", []
    assert hashlib.sha256(path.read_bytes()).hexdigest() == info["sha256"], f"{part} changed"
    for r in jsonl(path):
        prompt, answer = PROMPT.replace("{q}", r["question"]), " " + r["answer"]
        a, b = tok(prompt)["input_ids"], tok(answer)["input_ids"]
        assert a + b == tok(prompt + answer)["input_ids"], r["post"]
        out.append((a, b + [tok.eos_token_id]))
    return out


def loss_sum(model, row):
    """Summed loss over the answer and the end mark; the question is not learned."""
    prompt, answer = row
    ids = torch.tensor([prompt + answer], device="cuda")
    logits = model(input_ids=ids[:, :-1], use_cache=False, logits_to_keep=len(answer)).logits[0]
    return torch.nn.functional.cross_entropy(logits.float(), ids[0, -len(answer) :], reduction="sum")


@torch.no_grad()
def validate(model, rows):
    was = model.training
    model.eval()
    total = sum(float(loss_sum(model, r)) for r in rows)
    model.train(was)
    value = total / sum(len(a) for _, a in rows)
    assert math.isfinite(value), "validation loss is not finite"
    return value


def with_lora(model):
    torch.manual_seed(SEED)
    model = peft_().get_peft_model(model, peft_().LoraConfig(r=RANK, lora_alpha=ALPHA, lora_dropout=DROPOUT, target_modules=TARGETS, task_type="CAUSAL_LM"))
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    weights = [p for p in model.parameters() if p.requires_grad]
    assert all(p.dtype == torch.float32 for p in weights)
    return model, weights


def optimizer_for(weights, steps):
    opt = torch.optim.AdamW(weights, lr=RATE, weight_decay=0.0)
    warm = max(1, round(WARMUP * steps))
    return opt, torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (steps - s) / (steps - warm)))


def update(model, weights, opt, schedule, rows):
    """One step on a batch of texts, one text at a time. Returns the mean loss per learned token."""
    n, total = sum(len(a) for _, a in rows), 0.0
    for row in rows:
        loss = loss_sum(model, row) / n
        if not math.isfinite(float(loss)):
            sys.exit("STOPPED: a loss is not finite")
        loss.backward()
        total += float(loss)
    norm = float(torch.nn.utils.clip_grad_norm_(weights, CLIP))
    if not math.isfinite(norm):
        sys.exit("STOPPED: a gradient is not finite")
    opt.step()
    schedule.step()
    opt.zero_grad(set_to_none=True)
    return total, norm


def test(size):
    model, tok = load_base(size, DTYPE[size])
    rows = sorted(load_rows("writer-train", tok), key=lambda r: -len(r[0] + r[1]))
    checks = load_rows("writer-validation", tok)
    print("longest text", len(rows[0][0] + rows[0][1]), "tokens; median", len(rows[len(rows) // 2][0] + rows[len(rows) // 2][1]))
    largest = [0.0]

    def watch(_, __, out):
        out = out[0] if isinstance(out, tuple) else out
        largest[0] = max(largest[0], float(out.detach().abs().max()))

    hooks = [m.register_forward_hook(watch) for n, m in model.named_modules() if n.split(".")[-1] in ("mlp", "self_attn", "norm") or n.split(".")[-1].isdigit()]
    print("untrained validation loss on 30 answers %.4f" % validate(model.eval(), checks[:30]))
    model, weights = with_lora(model)
    opt, schedule = optimizer_for(weights, 1000)
    for i in range(3):
        print("step", i, "loss %.4f gradient %.3f" % update(model, weights, opt, schedule, rows[i * BATCH : (i + 1) * BATCH]))
    for h in hooks:
        h.remove()
    middle = rows[len(rows) // 2 : len(rows) // 2 + 3 * BATCH]
    torch.cuda.synchronize()
    started = time.time()
    for i in range(3):
        update(model, weights, opt, schedule, middle[i * BATCH : (i + 1) * BATCH])
    step = (time.time() - started) / 3
    before, folder = validate(model, checks[:30]), DATA / f"test-{size}"
    model.save_pretrained(folder)
    del model, weights, opt, schedule
    torch.cuda.empty_cache()
    again = validate(peft_().PeftModel.from_pretrained(load_base(size, DTYPE[size])[0], folder), checks[:30])
    torch.cuda.empty_cache()
    merged = merged_float16(size, folder)
    float16 = validate(merged, checks[:30])
    tok.padding_side = "left"
    asked = sorted((PROMPT.replace("{q}", r["question"]) for r in jsonl(DATA / "writer-validation.jsonl")), key=len)[-48:]
    enc, started = tok(asked, return_tensors="pt", padding=True).to("cuda"), time.time()
    with torch.inference_mode():
        made = merged.generate(**enc, do_sample=True, temperature=1.0, top_p=0.95, top_k=0, min_new_tokens=512, max_new_tokens=512, pad_token_id=tok.pad_token_id)
    print("sampled 48 x 512 tokens in %.0f s:" % (time.time() - started), repr(tok.decode(made[0, enc["input_ids"].shape[1] :])[:200]))
    print(json.dumps({"size": size, "largest_value": largest[0], "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1), "seconds_per_step": round(step, 1),
                      "hours_for_all_rounds": round(ROUNDS * math.ceil(len(rows) / BATCH) * step / 3600, 1), "loss_after": round(before, 4), "loss_after_reload": round(again, 4), "loss_merged_float16": round(float16, 4)}))
    assert abs(before - again) < 1e-3 and abs(before - float16) <= 0.01
    print("TEST_OK")


def train(size):
    folder = DATA / f"writer-{size}"
    folder.mkdir(exist_ok=True)
    model, tok = load_base(size, DTYPE[size])
    rows, checks = load_rows("writer-train", tok), load_rows("writer-validation", tok)
    per_round = math.ceil(len(rows) / BATCH)
    state_file, log_file = folder / "state.pt", OUT / f"training-{size}.json"
    log = {"size": size, "model": prompts_.MODELS[size], "format": str(DTYPE[size]), "train": len(rows), "validation": len(checks), "steps_per_round": per_round,
           "settings": {"rank": RANK, "alpha": ALPHA, "dropout": DROPOUT, "rate": RATE, "batch": BATCH, "rounds": ROUNDS, "seed": SEED, "warmup": WARMUP, "clip": CLIP}}
    log["data_sha256"] = {n: json.loads((OUT / "dataset.json").read_text())["parts"][n]["sha256"] for n in ("writer-train", "writer-validation")}
    fixed = json.loads(json.dumps(log))
    if not state_file.exists():
        log |= {"untrained_validation_loss": validate(model.eval(), checks), "rounds": [], "train_loss": [], "resumed_at": []}
        print("untrained validation loss %.4f" % log["untrained_validation_loss"], flush=True)
    model, weights = with_lora(model)
    opt, schedule = optimizer_for(weights, ROUNDS * per_round)
    step = 0
    if state_file.exists():
        state = torch.load(state_file, map_location="cpu", weights_only=False)
        with torch.no_grad():
            for p, saved in zip(weights, state["weights"], strict=True):
                p.copy_(saved)
        opt.load_state_dict(state["opt"])
        schedule.load_state_dict(state["schedule"])
        step, log = state["step"], state["log"]
        assert all(json.loads(json.dumps(log[k])) == v for k, v in fixed.items()), "the saved state belongs to other data or settings"
        log["resumed_at"].append(step)
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        print("resumed at step", step, flush=True)
    started, first = time.time(), step
    while step < ROUNDS * per_round:
        turn, at = divmod(step, per_round)
        ids = list(range(len(rows)))
        random.Random(f"{SEED}:{turn}").shuffle(ids)
        loss, norm = update(model, weights, opt, schedule, [rows[i] for i in ids[at * BATCH : (at + 1) * BATCH]])
        step += 1
        log["train_loss"].append(round(loss, 4))
        if step % 10 == 0:
            print(f"step {step}/{ROUNDS * per_round} loss {loss:.4f} gradient {norm:.3f} {(time.time() - started) / (step - first):.1f} s/step", flush=True)
        if step % per_round == 0:
            value = validate(model, checks)
            model.save_pretrained(folder / f"round-{turn + 1}")
            log["rounds"].append({"round": turn + 1, "validation_loss": value})
            print(f"ROUND {turn + 1} validation loss {value:.4f}", flush=True)
        if step % SAVE_EVERY == 0 or step % per_round == 0:
            partial = state_file.with_suffix(".tmp")
            torch.save({"weights": [p.detach().cpu() for p in weights], "opt": opt.state_dict(), "schedule": schedule.state_dict(), "step": step, "log": log,
                        "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state()}, partial)
            partial.replace(state_file)
    log["kept_round"] = min(log["rounds"], key=lambda r: (r["validation_loss"], r["round"]))["round"]
    log_file.write_text(json.dumps(log, indent=1) + "\n")
    print("TRAIN_DONE kept round", log["kept_round"], flush=True)


def merged_float16(size, adapter):
    """Merged in full precision on the CPU, then rounded once."""
    model = peft_().PeftModel.from_pretrained(load_base(size, torch.float32, "cpu")[0], adapter)
    return model.merge_and_unload().to(torch.float16).to("cuda").eval()


def merge(size):
    log_file = OUT / f"training-{size}.json"
    log = json.loads(log_file.read_text())
    target = DATA / f"writer-{size}" / "merged"
    from transformers import AutoTokenizer

    name, revision = prompts_.MODELS[size]
    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    adapter = DATA / f"writer-{size}" / f"round-{log['kept_round']}"
    model = merged_float16(size, adapter)
    value = validate(model, load_rows("writer-validation", tok))
    kept = log["rounds"][log["kept_round"] - 1]["validation_loss"]
    log["merged_float16_validation_loss"] = value
    log["adapter_sha256"] = hashlib.sha256((adapter / "adapter_model.safetensors").read_bytes()).hexdigest()
    log_file.write_text(json.dumps(log, indent=1) + "\n")
    print(f"validation loss {kept:.4f} in training, {value:.4f} merged in float16")
    assert abs(value - kept) <= 0.01, "the merged model is not the trained one"
    model.save_pretrained(target)
    tok.save_pretrained(target)
    print("MERGE_DONE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=("test", "train", "merge"))
    parser.add_argument("--size", choices=tuple(DTYPE), required=True)
    args = parser.parse_args()
    {"test": test, "train": train, "merge": merge}[args.what](args.size)
