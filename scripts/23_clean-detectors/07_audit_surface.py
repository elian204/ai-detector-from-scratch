#!/usr/bin/env python3
"""How well do surface features alone separate the classes, before and after cleaning?

A gradient-boosted tree on counts that carry no meaning: length, how the ends look, spacing,
punctuation and character rates. Anything it still finds after cleaning is either style, which a
detector may use, or a collection trace, which it should not. The strongest single features are
listed so the two can be told apart by eye.
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from textops import ends_mid_sentence, sentence_word_ranges, starts_lowercase

ROOT = Path("/data1/eli-bogdanov/clean_detectors_v1")
RATES = {
    "em_dash": "—", "en_dash": "–", "hyphen": "-", "comma": ",", "semicolon": ";", "colon": ":", "open_paren": r"\(", "bracket": r"\[",
    "digit": r"\d", "quote": '"', "apostrophe": "'", "dollar": r"\$", "backslash": r"\\", "slash": "/", "percent": "%", "equals": "=",
    "question": r"\?", "exclaim": "!", "non_ascii": r"[^\x00-\x7f]", "upper": "[A-Z]", "space_before_punct": r"\s[,.;:!?)]", "url": "http", "blank_line": r"\n\n",
    "asterisk": r"\*", "backtick": "`", "curly": "[“”‘’]", "ellipsis": r"\.\.\.", "initial_stub": r"\b[A-Z]\.", "citation": r"\(\d{4}\)|et al",
}


def features(text):
    n = len(text.split())
    sentences = [b - a for a, b in sentence_word_ranges(text)]
    return [n, starts_lowercase(text), ends_mid_sentence(text), len(text) / n, len(sentences) and np.mean(sentences), np.std(sentences)] + [
        100 * len(re.findall(p, text)) / n for p in RATES.values()]


NAMES = ["words", "starts_lowercase", "ends_mid", "chars_per_word", "sentence_mean", "sentence_sd", *RATES]


def run(train, test):
    x, y = np.array([features(t) for t, _ in train], float), np.array([l for _, l in train])
    xt, yt = np.array([features(t) for t, _ in test], float), np.array([l for _, l in test])
    model = HistGradientBoostingClassifier(random_state=0).fit(x, y)
    single = {n: roc_auc_score(yt, xt[:, i]) for i, n in enumerate(NAMES)}
    top = sorted(single.items(), key=lambda kv: -abs(kv[1] - 0.5))[:10]
    ends = NAMES.index("starts_lowercase"), NAMES.index("ends_mid")
    rule = (xt[:, ends[0]] + xt[:, ends[1]] > 0) == (yt == 0)
    return {"rows": [len(train), len(test)], "all_features_auc": round(roc_auc_score(yt, model.predict_proba(xt)[:, 1]), 4), "all_features_accuracy": round(model.score(xt, yt), 4), "majority_share": round(max(yt.mean(), 1 - yt.mean()), 4), "ends_rule_accuracy": round(float(rule.mean()), 4),
            "single_feature_auc_top10": {k: round(v, 3) for k, v in top}}


def main():
    corpora = sys.argv[1:] or ["main", "web"]
    out = {}
    if "main" in corpora:
        from datasets import load_dataset

        ds = load_dataset("rasbt/human-vs-ai-50k")
        out["main_raw"] = run(*[list(zip(ds[s]["text"], ds[s]["label"])) for s in ("train", "test")])
    for corpus in corpora:
        rows = {s: [json.loads(line) for line in (ROOT / f"data/{corpus}-{s}.jsonl").open()] for s in ("train", "test")}
        out[f"{corpus}_clean_with_crops"] = run(*[[(r["text"], r["label"]) for r in rows[s]] for s in ("train", "test")])
        if corpus == "main":
            base = {s: {r["pair"] for r in rows[s] if r["origin"].startswith("base")} for s in rows}  # with their human partners
            out["main_clean_base_pairs_only"] = run(*[[(r["text"], r["label"]) for r in rows[s] if r["pair"] in base[s]] for s in ("train", "test")])
    print(json.dumps(out, indent=1))
    path = Path(__file__).resolve().parents[2] / "results/clean-detectors/surface-audit.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps(old | out, indent=1))


if __name__ == "__main__":
    main()
