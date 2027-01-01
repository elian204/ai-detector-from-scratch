#!/usr/bin/env python3
"""Train one clean detector with the published recipe of the repository's notebooks.

Unchanged from the notebooks: AdamW 5e-5, batch 16, weight decay 0.01, 10% warm-up, up to 5 epochs,
best epoch by validation accuracy with patience 1, temperature fitted on validation, and for Qwen3
the variable readout at <|im_end|>. Changed: fp16 autocast over float32 weights, because this GPU has
no native bfloat16, and no FlashAttention or torch.compile.

Added on 1 January 2027, for the main-n1 corpus only: Qwen3's last layer runs in float32 (last_layer_in_float32).

The test split is not read here.
"""

import argparse
import json
from pathlib import Path

ROOT = Path("/data1/eli-bogdanov/clean_detectors_v1")
BASES = {
    "distilbert": ("distilbert/distilbert-base-uncased", "encoder", 512),
    "roberta": ("FacebookAI/roberta-base", "encoder", 512),
    "qwen3": ("Qwen/Qwen3-0.6B", "causal", 1024),
}


def last_layer_in_float32(model):
    """The first main-n1 run died in epoch 1: the last MLP's output passed 65,504, the largest float16 number, and the
    loss became NaN. The residual stream is float32 already, so this layer alone needs to leave autocast."""
    import torch

    layer = model.model.layers[-1]
    forward = layer.forward

    def full(hidden_states, *args, **kwargs):
        def up(x):
            return x.float() if torch.is_tensor(x) and x.is_floating_point() else tuple(map(up, x)) if isinstance(x, tuple) else x
        with torch.autocast("cuda", enabled=False):
            return forward(up(hidden_states), *map(up, args), **{k: up(v) for k, v in kwargs.items()})

    layer.forward = full


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=BASES)
    parser.add_argument("--corpus", choices=("main", "web", "main-n1"), required=True)
    parser.add_argument("--limit", type=int, default=None, help="pilot on the first N training rows")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    import numpy as np
    import torch
    from datasets import Dataset
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                              EarlyStoppingCallback, Trainer, TrainerCallback, TrainingArguments, set_seed)

    class StopOnNaN(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            assert np.isfinite([float(v) for k, v in (logs or {}).items() if k.endswith("loss")]).all(), f"non-finite loss: {logs}"

    base, kind, max_length = BASES[args.name]
    out = args.out or ROOT / "models" / f"{args.name}-{args.corpus}"
    set_seed(17)
    tok = AutoTokenizer.from_pretrained(base)
    tok.padding_side = "right"

    def rows(split):
        return [json.loads(line) for line in (ROOT / f"data/{args.corpus}-{split}.jsonl").open()]

    def encode(batch):
        if kind == "encoder":
            return tok(batch["text"], truncation=True, max_length=max_length)
        enc = tok(batch["text"], add_special_tokens=False, truncation=True, max_length=max_length - 1)
        return {"input_ids": [i + [tok.eos_token_id] for i in enc["input_ids"]], "attention_mask": [m + [1] for m in enc["attention_mask"]]}

    data = {}
    for split in ("train", "validation"):
        r = rows(split)[: args.limit if split == "train" else None]
        data[split] = Dataset.from_dict({"text": [x["text"] for x in r], "label": [x["label"] for x in r]}).map(
            encode, batched=True, remove_columns=["text"])
        longest = max(map(len, data[split]["input_ids"]))
        full = max(len(tok(x["text"])["input_ids"]) for x in r)
        assert full + 1 <= max_length or kind == "encoder" and full <= max_length, f"{split}: a text of {full} tokens would be cut"
        print(split, len(r), "rows, longest", longest)
    model = AutoModelForSequenceClassification.from_pretrained(
        base, num_labels=2, id2label={0: "HUMAN", 1: "AI"}, label2id={"HUMAN": 0, "AI": 1}, dtype=torch.float32)
    if kind == "causal":
        model.config.pad_token_id = tok.pad_token_id
        model.config.use_cache = False
        if args.corpus == "main-n1":
            last_layer_in_float32(model)
    accumulate = 2 if kind == "causal" else 1  # the same batch of 16, in two halves so that Qwen3 fits in 22 GB
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(out / "checkpoints"), learning_rate=5e-5, per_device_train_batch_size=16 // accumulate, gradient_accumulation_steps=accumulate, per_device_eval_batch_size=32,
            num_train_epochs=args.epochs, weight_decay=0.01, warmup_steps=0.1, eval_strategy="epoch", save_strategy="epoch",
            logging_steps=100, load_best_model_at_end=True, metric_for_best_model="accuracy", greater_is_better=True,
            save_total_limit=1, save_only_model=True, fp16=True, train_sampling_strategy="group_by_length", logging_nan_inf_filter=False, report_to="none", seed=17, data_seed=17,
        ),
        train_dataset=data["train"], eval_dataset=data["validation"], processing_class=tok,
        data_collator=DataCollatorWithPadding(tok, pad_to_multiple_of=8),
        compute_metrics=lambda p: {"accuracy": float((np.argmax(p.predictions, axis=1) == p.label_ids).mean())},
        callbacks=[EarlyStoppingCallback(early_stopping_patience=1), StopOnNaN()],
    )
    result = trainer.train()
    pred = trainer.predict(data["validation"])
    logits, labels = torch.tensor(pred.predictions, dtype=torch.float64), torch.tensor(pred.label_ids)
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    assert torch.isfinite(logits).all() and np.isfinite(losses).all(), "non-finite loss or logits"
    log_t = torch.zeros((), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=50, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    opt.step(closure)
    assert 0 < float(log_t.exp()) < 100, f"temperature {float(log_t.exp())}"
    trainer.save_model(out)
    tok.save_pretrained(out)
    config = {
        "dataset": f"clean-detectors/{args.corpus}", "base_model": base, "label_mapping": {"human": 0, "ai": 1}, "max_length": max_length,
        "decision_threshold": 0.5, "calibration": "temperature scaling", "temperature": float(log_t.exp()),
        "best_validation_accuracy": trainer.state.best_metric, "epochs_run": trainer.state.epoch, "random_state": 17,
        "training_runtime_seconds": result.metrics["train_runtime"], "train_rows": len(data["train"]),
    }
    if kind == "causal":
        config |= {"readout_position": "variable", "context_length": max_length, "max_text_length": max_length - 1}
    (out / "detector-config.json").write_text(json.dumps(config, indent=2) + "\n")
    print("DONE", json.dumps(config))


if __name__ == "__main__":
    main()
