#!/usr/bin/env python3
"""The paid judge calls of step 2. One spend ledger for everything here, limit $9.50.

qualify   gpt-6.2-sol on the 30 held-out pairs, the 10 identical answers and the 59 primary pairs of the
          4B check. Writes judging/qualification.json with the choice of the second judge
project   pairs, calls and projected cost of both tests. No call
freeze    pin the plan, the pairs, the texts, the judge choice and the code
run B|A   judge one test. Refuses unless the freeze matches and is committed. A needs a finished B
          whose stop rule did not fire
report    the N1 win rate next to the human win rate, and ten random pairs that the human answer lost,
          with their texts, written outside the repository

Calls, retries, letter reading, the cache and the reservations are those of the runner of the earlier
checks, scripts/21_pool-tradeoff/judge_pairs.py, which is loaded unchanged. Every pair is sent in both
orders. A side wins only when both orders name it. The two orders are separate calls even when the two
texts are the same. Nothing of a reply but its letter, token counts and model id leaves the private cache.
"""

import argparse
import hashlib
import importlib.util
import json
import random
import re
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
OUT = PROJECT / "results/clean-detectors/step2/judging"
TEXTS = Path("/data1/eli-bogdanov/clean_detectors_v1/step2/judge-pairs-text.jsonl")
CACHE = Path.home() / ".cache/clean-detectors-step2"
RUNNER = PROJECT / "scripts/21_pool-tradeoff/judge_pairs.py"
OPUS, SOL, GPT = "claude-opus-5-5", "gpt-6.2-sol", "gpt-5.5"
LIMIT_USD, WORKERS = 9.50, 4
PINNED = CACHE / "freeze-in-use.json"  # the freeze of the first paid test call; no other is accepted after it
FROZEN = {name: OUT / name for name in ("PLAN.md", "pairs.json", "qualification.json")} | {
    "judge-pairs-text.jsonl": TEXTS, "17_judge.py": Path(__file__).resolve(), "judge_pairs.py": RUNNER}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_runner():
    """The runner of the earlier checks, byte for byte, plus the price of the new judge."""
    assert sha(RUNNER) == json.loads((PROJECT / "results/grpo-pool-4b/judging/freeze.json").read_text())["runner_sha256"], "the runner changed"
    spec = importlib.util.spec_from_file_location("judge_pairs", RUNNER)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.RATES[SOL] = (2.0, 10.0)  # developers.openai.com/api/docs/pricing, 1 January 2027
    # Only these refusals are certainly not billed. A 502 or 503 may follow a finished reply, so it stays on the ledger.
    runner.refused_unbilled = lambda status: status in (429, 529) or 400 <= status < 500 and status != 408
    return runner


def one_model_transport(runner, known):
    """One request per reservation, repeated only after a refusal that is certainly not billed. A reply from any
    model but the expected one stops the run: for each judge the first reply, or the qualification, fixes the id."""

    class Checked(runner.Transport):
        ids, guard = dict(known), threading.Lock()

        def call(self, model, prompt):
            for wait in (5, 20, 60, None):
                status, payload = self._once(model, prompt)
                if status not in (429, 529) or wait is None:
                    break
                time.sleep(wait)
            if status == 200:
                got = payload.get("model")
                if not isinstance(got, str) or not re.fullmatch(re.escape(model) + r"(-\d{4}-\d{2}-\d{2}|-\d{8})?", got):
                    raise RuntimeError(f"asked for {model}, got another model")
                with self.guard:
                    if self.ids.setdefault(model, got) != got:
                        raise RuntimeError(f"{model} changed its version during the run")
            return status, payload

    return Checked(runner.load_env(runner.DEFAULT_ENV))


def open_judge(runner, protocol, known=()):
    """Cache keys carry the protocol; the ledger, and so the limit, is shared by every protocol."""
    namespace = hashlib.sha256(json.dumps([protocol, sha(RUNNER), runner.EVAL_INSTRUCTION, runner.LAYOUT_TAG, runner.MAX_OUTPUT_TOKENS], sort_keys=True).encode()).hexdigest()[:16]
    return runner.Judge(one_model_transport(runner, known), CACHE / f"calls-{namespace}.json", LIMIT_USD, namespace=namespace, ledger_path=CACHE / "ledger.jsonl")


def ask(runner, judge, model, question, x, y):
    """Both orders of one pair. Attempts 0 and 1 belong to the first order, 2 and 3 to the second."""
    letters, strict, calls = [], [], []
    for order, (a, b) in enumerate(((x, y), (y, x))):
        prompt = runner.build_prompt(runner.EVAL_INSTRUCTION, question, a, b)
        for attempt in (2 * order, 2 * order + 1):
            record = judge._one(model, prompt, attempt)
            calls.append({"order": order + 1, **{k: record[k] for k in ("model", "letter", "complete", "input_tokens", "output_tokens", "cost_usd")}})
            if record["letter"] is not None:
                break
        letters.append(record["letter"])
        strict.append(record["strict_letter"])
    return {"letters": letters, "outcome": runner.orders_outcome(*letters), "why": runner.pair_breakdown(letters), "strict_outcome": runner.orders_outcome(*strict), "calls": calls}


def run_jobs(runner, judge, jobs):
    """jobs: (key, model, question, x, y). Returns {(key, model): verdict}. Finished calls are kept in the cache if one fails."""
    stop = []

    def one(job):
        if stop:
            return None
        try:
            return ask(runner, judge, *job[1:])
        except Exception as error:  # the limit, a refusal, a lost reply: start nothing new
            code = re.search(r"HTTP \d+|asked for .*|.* changed its version.*", str(error))  # never the provider's own words
            stop.append(f"{job[0]} {job[1]}: {type(error).__name__} {code.group(0) if code else ''}")
            return None

    first = {job[1]: i for i, job in reversed(list(enumerate(jobs)))}  # one pair per judge alone, before anything runs in parallel
    for i in first.values():
        one(jobs[i])
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        results = list(pool.map(one, jobs))  # the pairs above come from the cache
    print(f"spent or at risk in total ${judge.total_spent_usd:.4f} of ${LIMIT_USD}")
    if stop:
        sys.exit("STOPPED, unfinished, nothing decided: " + "; ".join(stop))
    return {(job[0], job[1]): r for job, r in zip(jobs, results)}


def call_summary(verdicts):
    out = {}
    for model in sorted({m for _, m in verdicts}):
        calls = [c for (_, m), v in verdicts.items() if m == model for c in v["calls"]]
        n = len(calls)
        out[model] = {"calls": n, "returned_model": dict(Counter(c["model"] for c in calls)), "unfinished_replies": sum(not c["complete"] for c in calls),
                      "no_letter": sum(c["letter"] is None for c in calls), "input_tokens": sum(c["input_tokens"] for c in calls), "output_tokens": sum(c["output_tokens"] for c in calls),
                      "cost_usd": round(sum(c["cost_usd"] for c in calls), 4)}
    return out


# ---------------------------------------------------------------- qualification

def qualify():
    runner = load_runner()
    gold = json.loads((PROJECT / "results/grpo-judge-methods-heldout-gold.json").read_text())["pairs"]
    same = {"validation-00015": 0, "validation-00006": 3, "validation-00011": 0, "validation-00004": 1, "validation-00002": 3,
            "validation-00008": 1, "validation-00005": 2, "validation-00012": 3, "validation-00003": 1, "validation-00016": 2}
    bases = [r for r in map(json.loads, (PROJECT / "results/grpo-base-detector-scores/base-answers.jsonl").open()) if same.get(r["prompt_id"]) == r["index"]]
    primary = json.loads((PROJECT / "results/grpo-pool-4b/judging/primary-pairs.json").read_text())
    stored = {(v["pair_id"], v["model"]): v for v in json.loads((PROJECT / "results/grpo-pool-4b/judging/check1-verdicts.json").read_text())["verdicts"]}
    assert (len(gold), len(bases), len(primary)) == (30, 10, 59)
    jobs = [(f"heldout:{p['pair_id']}", SOL, p["question"], p["corrected_text"], p["false_text"]) for p in gold]
    jobs += [(f"identical:{r['prompt_id']}", SOL, r["question"], r["text"], r["text"]) for r in bases]
    jobs += [(f"primary:{p['pair_id']}", SOL, p["question"], p["a_text"], p["b_text"]) for p in primary]
    judge = open_judge(runner, "qualify")
    verdicts = run_jobs(runner, judge, jobs)
    part = lambda name: {k.split(":", 1)[1]: v for (k, _), v in verdicts.items() if k.startswith(name + ":")}
    right = sum(v["outcome"] == "x" for v in part("heldout").values())
    identical_wins = sum(v["outcome"] != "tie" for v in part("identical").values())
    sol = {k: v["outcome"] for k, v in part("primary").items()}
    against = {}
    for model in (OPUS, GPT):
        other = {k: stored[(k, model)]["outcome"] for k in sol}
        both = [k for k in sol if "tie" not in (sol[k], other[k])]
        against[model] = {"both_pick_a_winner": len(both), "same_winner": sum(sol[k] == other[k] for k in both), "ties_of_other_judge": sum(v == "tie" for v in other.values())}
    o, g = ({k: stored[(k, m)]["outcome"] for k in sol} for m in (OPUS, GPT))
    both = [k for k in sol if "tie" not in (o[k], g[k])]
    agree = against[OPUS]["same_winner"] / against[OPUS]["both_pick_a_winner"] if against[OPUS]["both_pick_a_winner"] else 0
    passed = {"heldout_and_identical": right >= 29 and identical_wins == 0, "agrees_with_opus": agree >= 0.90}
    primary_calls = [c for v in part("primary").values() for c in v["calls"]]
    means = {k: sum(c[k] for c in primary_calls) / len(primary_calls) for k in ("input_tokens", "output_tokens")}
    result = {"judge": SOL, "reasoning_effort": "low", "heldout_right_in_both_orders": right, "heldout_pairs": 30, "identical_pairs_counted_as_a_win": identical_wins, "identical_pairs": 10,
              "identical_letters": dict(Counter(str(l) for v in part("identical").values() for l in v["letters"])),
              "primary_pairs": 59, "sol_ties": sum(v == "tie" for v in sol.values()), "sol_why": dict(Counter(v["why"] for v in part("primary").values())), "sol_against": against, "agreement_with_opus": round(agree, 4),
              "gpt55_against_opus_for_comparison": {"both_pick_a_winner": len(both), "same_winner": sum(o[k] == g[k] for k in both)},
              "passed": passed, "second_judge": SOL if all(passed.values()) else GPT, "calls": call_summary(verdicts), "spent_usd": round(judge.total_spent_usd, 4), "primary_call_means": means,
              "verdicts": {k: {"letters": v["letters"], "outcome": v["outcome"], "returned_models": [c["model"] for c in v["calls"]]} for (k, _), v in verdicts.items()}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "qualification.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "verdicts"}, indent=1))


# ---------------------------------------------------------------- the two tests

def load_pairs():
    """The pairs and their texts, checked against the rules of the plan."""
    public, texts = json.loads((OUT / "pairs.json").read_text()), [json.loads(line) for line in TEXTS.open()]
    assert len(public) == len(texts)
    a, b = ({p["qid"]: p for p in public if p["test"] == t} for t in "AB")
    assert len(a) + len(b) == len(public) and set(a) <= set(b) and [p["test"] for p in public] == ["B"] * len(b) + ["A"] * len(a)
    for p in public:
        assert p["qid"].startswith("eli5:") and p["y"] == b[p["qid"]]["y"] and p["y"]["id"].startswith(f"4b|{p['qid']}|current|t0.8|")
        assert p["x"]["id"] == p["qid"] if p["test"] == "B" else p["x"]["id"].startswith(f"4b|{p['qid']}|N1|t1.0|")
        assert all(150 <= p[s]["words"] <= 300 for s in "xy") and abs(p["x"]["words"] - p["y"]["words"]) <= 0.2 * max(p["x"]["words"], p["y"]["words"])
    for p, t in zip(public, texts):
        assert (p["test"], p["qid"]) == (t["test"], t["qid"])
        for side in "xy":
            assert hashlib.sha256(t[f"{side}_text"].encode()).hexdigest() == p[side]["sha256"], p["qid"]
    return public, texts


def second_judge():
    return json.loads((OUT / "qualification.json").read_text())["second_judge"]


def project():
    """Cost per call = input from this judge's tokens per word on earlier pairs, output from its earlier mean."""
    runner = load_runner()
    public, _ = load_pairs()
    spent = sum(json.loads(line)["cost_usd"] for line in (CACHE / "ledger.jsonl").open())
    earlier = {}
    words = lambda t: len(t.split())
    primary = json.loads((PROJECT / "results/grpo-pool-4b/judging/primary-pairs.json").read_text())
    for path in (Path.home() / ".cache/grpo-pool-4b").glob("judge-calls-*.json"):
        for r in json.loads(path.read_text()).values():
            earlier.setdefault(r["requested"], []).append((r["input_tokens"], r["output_tokens"]))
    qualified = json.loads((OUT / "qualification.json").read_text())
    mean_words = {"primary": sum(words(p["a_text"]) + words(p["b_text"]) + words(p["question"]) for p in primary) / len(primary)}
    out, total = {"already_spent": round(spent, 4)}, spent
    for test in "BA":
        part = [p for p in public if p["test"] == test]
        for model in (OPUS, second_judge()):
            n = 2 * len(part)
            if model == SOL:
                tokens_in, tokens_out = qualified["primary_call_means"]["input_tokens"], qualified["primary_call_means"]["output_tokens"]
            else:
                tokens_in, tokens_out = (sum(c[i] for c in earlier[model]) / len(earlier[model]) for i in (0, 1))
            scale = sum(p["x"]["words"] + p["y"]["words"] + 20 for p in part) / len(part) / mean_words["primary"]
            usd = n * (tokens_in * max(scale, 1) * runner.RATES[model][0] + tokens_out * runner.RATES[model][1]) / 1e6 * 1.05  # 5% for retries
            out[f"{test} {model}"] = {"calls": n, "usd": round(usd, 2)}
            total += usd
    out["projected_total"] = round(total, 2)
    print(json.dumps(out, indent=1))
    return total


def freeze():
    load_pairs()
    if PINNED.exists() or (OUT / "test-B.json").exists() or (OUT / "test-A.json").exists():
        sys.exit("a test call was already made under an earlier freeze")
    assert "@@" not in (OUT / "PLAN.md").read_text(), "the plan has open places"
    total = project()
    if total > LIMIT_USD:
        sys.exit(f"projected ${total:.2f} is over ${LIMIT_USD}: ask first")
    (OUT / "freeze.json").write_text(json.dumps({"judges": [OPUS, second_judge()], "limit_usd": LIMIT_USD, "projected_total_usd": round(total, 2), "sha256": {n: sha(p) for n, p in FROZEN.items()}}, indent=1) + "\n")


def check_freeze():
    manifest = json.loads((OUT / "freeze.json").read_text())
    for name, path in FROZEN.items():
        if sha(path) != manifest["sha256"][name]:
            sys.exit(f"{name} changed since the freeze")
    for path in (OUT / "freeze.json", *(p for p in FROZEN.values() if PROJECT in p.parents)):
        relative = path.relative_to(PROJECT).as_posix()
        head = subprocess.run(["git", "show", f"HEAD:{relative}"], cwd=PROJECT, capture_output=True)
        if head.returncode or head.stdout != path.read_bytes():
            sys.exit(f"{relative} is not committed as it is")
    assert manifest["judges"] == [OPUS, second_judge()]
    return manifest


def rate(runner, outcomes):
    c = Counter(outcomes)
    n = c["x"] + c["y"]
    return {"pairs": len(outcomes), "wins": c["x"], "losses": c["y"], "ties": c["tie"], "win_rate": round(c["x"] / n, 4) if n else None,
            "wilson95": runner.wilson(c["x"], n), "ties_as_half": round((c["x"] + c["tie"] / 2) / len(outcomes), 4) if outcomes else None}


def stop_rule(runner, verdicts, judges):
    """Human answers clearly lose: for either judge the upper end of the interval is below 50%."""
    high = [rate(runner, [v[m]["outcome"] for v in verdicts.values()])["wilson95"][1] for m in judges]
    return any(h is not None and h < 0.5 for h in high)


def run(test):
    manifest = check_freeze()
    digest = sha(OUT / "freeze.json")
    if PINNED.exists() and json.loads(PINNED.read_text()) != digest:
        sys.exit("another freeze was used for the first test call")
    runner = load_runner()
    judges = manifest["judges"]
    public, texts = load_pairs()
    if test == "A":
        if not (OUT / "test-B.json").exists():
            sys.exit("test B comes first")
        b = json.loads((OUT / "test-B.json").read_text())
        assert b["freeze_sha256"] == digest and set(b["verdicts"]) == {p["qid"] for p in public if p["test"] == "B"}
        if stop_rule(runner, b["verdicts"], judges):
            sys.exit("the stop rule fired in test B: test A must not run")
    members = [(p, t) for p, t in zip(public, texts) if p["test"] == test]
    known = {m: next(iter(c["returned_model"])) for m, c in json.loads((OUT / "qualification.json").read_text())["calls"].items()}
    judge = open_judge(runner, ["step2", manifest["sha256"]], known)
    PINNED.write_text(json.dumps(digest))
    verdicts = run_jobs(runner, judge, [(p["qid"], m, t["question"], t["x_text"], t["y_text"]) for p, t in members for m in judges])
    groups = {"all": lambda p: True, "x passes all three": lambda p: p["x"]["passes_all_three"], "x does not pass all three": lambda p: not p["x"]["passes_all_three"],
              "x longer": lambda p: p["x"]["words"] > p["y"]["words"], "x shorter": lambda p: p["x"]["words"] < p["y"]["words"]}
    table = {name: {m: rate(runner, [verdicts[(p["qid"], m)]["outcome"] for p, _ in members if keep(p)]) for m in judges} for name, keep in groups.items()}
    table["all, letter-only replies"] = {m: rate(runner, [verdicts[(p["qid"], m)]["strict_outcome"] for p, _ in members]) for m in judges}
    out = {"test": test, "freeze_sha256": digest, "judges": judges, "table": table, "why": {m: dict(Counter(verdicts[(p["qid"], m)]["why"] for p, _ in members)) for m in judges},
           "both_judges_decide": sum(all(verdicts[(p["qid"], m)]["outcome"] != "tie" for m in judges) for p, _ in members),
           "and_name_the_same_side": sum(len({verdicts[(p["qid"], m)]["outcome"] for m in judges}) == 1 and verdicts[(p["qid"], judges[0])]["outcome"] != "tie" for p, _ in members),
           "calls": call_summary(verdicts), "spent_usd_in_total": round(judge.total_spent_usd, 4)}
    if test == "B":
        out["stop_rule_fired"] = stop_rule(runner, {p["qid"]: {m: verdicts[(p["qid"], m)] for m in judges} for p, _ in members}, judges)
    out["verdicts"] = {p["qid"]: {m: {"letters": verdicts[(p["qid"], m)]["letters"], "outcome": verdicts[(p["qid"], m)]["outcome"],
                                     "returned_models": [c["model"] for c in verdicts[(p["qid"], m)]["calls"]]} for m in judges} for p, _ in members}
    (OUT / f"test-{test}.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "verdicts"}, indent=1))


def label(r):
    """The rule of the earlier runs, for one judge."""
    if r["win_rate"] is None:
        return "inconclusive"
    if r["win_rate"] >= 0.45:
        return "no large penalty seen"
    return "penalty" if r["win_rate"] <= 0.35 and r["wilson95"][1] < 0.5 else "inconclusive"


def report(draws=10000):
    import numpy as np

    runner = load_runner()
    b, a = (json.loads((OUT / f"test-{t}.json").read_text()) if (OUT / f"test-{t}.json").exists() else None for t in "BA")
    _, texts = load_pairs()
    lost = [q for q, v in b["verdicts"].items() if any(x["outcome"] == "y" for x in v.values())]
    by_id = {t["qid"]: t for t in texts if t["test"] == "B"}
    lines = ["# Ten random pairs that the human answer lost", "", f"Drawn from the {len(lost)} test B pairs in which at least one judge preferred the 4B answer in both orders. Private: the human texts must not go into the repository.", ""]
    for i, q in enumerate(random.Random(20270103).sample(sorted(lost), min(10, len(lost))), 1):
        result = ", ".join(f"{m}: " + {"x": "human wins", "y": "human loses", "tie": "tie"}[v["outcome"]] for m, v in b["verdicts"][q].items())
        lines += [f"## {i}. {by_id[q]['question']}", "", result, "", "**Human answer**", "", by_id[q]["x_text"], "", "**4B answer**", "", by_id[q]["y_text"], ""]
    (TEXTS.parent / "lost-human-pairs.md").write_text("\n".join(lines))
    if not a:
        return
    out, rng = {}, np.random.default_rng(0)
    for m in b["judges"]:
        questions = sorted(a["verdicts"])  # the same questions, and the same Y, on both sides of the comparison
        code = lambda t, q: {"x": (1, 1), "y": (0, 1), "tie": (0, 0)}[t["verdicts"][q][m]["outcome"]]
        human, n1 = (np.array([code(t, q) for q in questions], float) for t in (b, a))
        pick = rng.integers(0, len(questions), (draws, len(questions)))
        pick = pick[(n1[pick, 1].sum(1) > 0) & (human[pick, 1].sum(1) > 0)]
        ratio = lambda v, idx: v[idx, 0].sum(-1) / v[idx, 1].sum(-1)
        gap = ratio(n1, pick) - ratio(human, pick)
        everyone = np.arange(len(questions))
        out[m] = {"n1": a["table"]["all"][m], "human": b["table"]["all"][m], "human_on_the_questions_of_test_a": rate(runner, [b["verdicts"][q][m]["outcome"] for q in questions]),
                  "n1_minus_human": round(float(ratio(n1, everyone) - ratio(human, everyone)), 4), "n1_minus_human_95": [round(float(v), 4) for v in np.percentile(gap, [2.5, 97.5])],
                  "n1_passes_all_three": a["table"]["x passes all three"][m], "n1_does_not_pass_all_three": a["table"]["x does not pass all three"][m], "label": label(a["table"]["all"][m])}
    labels = {v["label"] for v in out.values()}
    out["label"] = labels.pop() if len(labels) == 1 else "inconclusive, judges differ"
    (OUT / "comparison.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=("qualify", "project", "freeze", "run", "report"))
    parser.add_argument("test", nargs="?", choices=("A", "B"))
    args = parser.parse_args()
    if args.what == "run":
        run(args.test or parser.error("run needs A or B"))
    else:
        {"qualify": qualify, "project": project, "freeze": freeze, "report": report}[args.what]()
