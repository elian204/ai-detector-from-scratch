#!/usr/bin/env python3
"""Shape the step 2 answers and score them with the three clean detectors. No API.

shape  apply the frozen length rule to every generated answer and record how it ended
score  P(AI) of every kept answer and every human reference text, for one detector
"""

import argparse
import importlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT / "src"), str(Path(__file__).parent)]
from textops import canonicalise, mostly_latin, sentence_word_ranges, slice_words, trim_to_whole_sentences

prompts_ = importlib.import_module("11_step2_prompts")
evaluate = importlib.import_module("08_evaluate")
DATA, LOW, HIGH, MAX_TOKENS, jsonl, words = prompts_.DATA, prompts_.LOW, prompts_.HIGH, prompts_.MAX_TOKENS, prompts_.jsonl, prompts_.words
CLEAN = ("clean_qwen3", "clean_distilbert", "clean_roberta_web")
# After at least one finished sentence, the scaffolding of a prompt appears again.
SECOND_ITEM = re.compile(r"[.!?][\"')\]]*\s+(?:Question|Q|Title|A reader asks|Another reader asks|Our correspondent replies|Course handout|Reading before the next class)\b(?:[:,]| \d)")


def is_loop(text):
    """At least a fifth of the 4-word runs repeat an earlier one, or one 8-word run appears three times.

    On 2,005 held-out human texts of 150-300 words this is true for 0.8%.
    """
    w = re.findall(r"[^\W_]+(?:'\w+)?", text.lower())
    runs = {n: Counter(tuple(w[i : i + n]) for i in range(len(w) - n + 1)) for n in (4, 8)}
    total = sum(runs[4].values())
    return bool(total) and (5 * (total - len(runs[4])) >= total or max(runs[8].values(), default=0) >= 3)


def shape(raw, hit_cap, tokens):
    """The answer as it is judged, and what was removed from it."""
    clean = canonicalise(raw)
    whole = trim_to_whole_sentences(clean)
    ends = [last for _, last in sentence_word_ranges(whole) if last <= HIGH] if whole else []
    allowed = len(ends)
    text = slice_words(whole, 0, ends[-1]) if ends else ""
    while ends and tokens(text) > MAX_TOKENS:
        ends.pop()
        text = slice_words(whole, 0, ends[-1]) if ends else ""
    thrown = ("empty" if not clean else "other script" if not mostly_latin(clean) else "under 150 words" if words(text) < LOW else None)
    # The first reason that applies. hit_cap, over_300 and unfinished_tail also stay on record separately.
    cut = "length rule" if text != whole else "token limit" if hit_cap else "unfinished last sentence" if text != clean else None
    return {"text": text, "words": words(text), "words_generated": words(clean), "thrown_out": thrown, "ended_itself": not hit_cap, "cut_by": cut,
            "over_300": words(whole) > HIGH, "over_511_tokens": len(ends) < allowed, "unfinished_tail": whole != clean,
            "finished": cut is None, "loop_full": is_loop(clean), "loop_text": is_loop(text), "second_item": bool(SECOND_ITEM.search(text))}


def token_counter():
    from transformers import AutoTokenizer

    toks = [AutoTokenizer.from_pretrained(PROJECT / "models" / m) for m in ("distilbert", "qwen3-variable")]
    toks.append(AutoTokenizer.from_pretrained("FacebookAI/roberta-base"))
    return lambda text: max(len(t(text, verbose=False)["input_ids"]) for t in toks)


def shape_all():
    tokens = token_counter()
    out = []
    for size in prompts_.included_models():
        wanted = [r["id"] for r in jsonl(DATA / f"prompts-{size}.jsonl")]
        rows = [r for path in DATA.glob(f"gen-{size}*.jsonl") for r in jsonl(path)]
        by_id = {r["id"]: r for r in rows}
        assert len(rows) == len(by_id) and by_id.keys() == set(wanted), (size, len(rows), len(wanted))
        for i in wanted:
            r = by_id[i]
            keep = ("id", "qid", "set", "size", "framing", "setting", "answer", "gen_tokens")
            out.append({k: r[k] for k in keep} | {"raw": r["text"]} | shape(r["text"], r["hit_cap"], tokens))
    (DATA / "answers.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    print(len(out), "answers;", Counter((r["size"], r["thrown_out"]) for r in out))


def score(name):
    from ai_detector import load_classifier

    path = DATA / f"scores-{name}.json"
    known = json.loads(path.read_text()) if path.exists() else {}
    wanted = {r["text"] for r in jsonl(DATA / "human.jsonl")}
    if (DATA / "answers.jsonl").exists():
        wanted |= {r["text"] for r in jsonl(DATA / "answers.jsonl") if not r["thrown_out"]}
    texts = sorted(wanted - known.keys(), key=lambda t: (len(t), t))
    registry, artifact = evaluate.DETECTORS[name]
    scores = load_classifier(registry, artifact_path=artifact, device="cuda").score_many(texts, batch_size=16) if texts else []
    assert len(scores) == len(texts) and all(s == s for s in scores)
    path.write_text(json.dumps(known | dict(zip(texts, scores)), ensure_ascii=False))
    print("DONE", name, len(texts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=("shape", "score"))
    parser.add_argument("--detector", choices=CLEAN)
    args = parser.parse_args()
    if args.what == "score" and not args.detector:
        parser.error("score needs --detector")
    shape_all() if args.what == "shape" else score(args.detector)
