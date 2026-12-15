#!/usr/bin/env python3
"""Judge frozen pairs with the evaluation judges, both orders, agreed pairs only.

Two modes.

  check1   Each canonical pair in `results/grpo-pool-tradeoff/pairs.json` is
           judged once by `claude-opus-5-5` and once by `gpt-5.5`, with the
           lower-indexed answer in slot A and then in slot B. A side wins only
           when both orders name it. Every selection (raw z, DistilBERT,
           whitespace-flattened z) then reads that one verdict from its own
           high side. Win rate = high wins / (high wins + low wins), ties left
           out, with a Wilson 95% interval.

  item2    Score the 50 evaluation pairs of L9 step 20 and L7 step 40 with the
           Sonnet JSON reward judge, both orders, and compare with the Opus
           outcome stored in each eval file, pair by pair.

Protocols are reconstructed from `results/grpo-eval-judge-qualification.md` and
`results/grpo-sonnet-json.md`, because the original evaluation scripts were not
committed. The exact whitespace of the original prompt layout is not recorded.

A reply that did not finish (token limit, refusal, cut-off) counts as no letter.
A paid call that fails is not retried when the failure is a network error,
because it may have been billed; rerun and the cache keeps finished calls.

API keys are read from an env file outside the repository and never printed or
cached. Every call is cached by hash of (model, prompt, attempt); the cache holds
the parsed letters, the first 400 characters of the reply, token counts, and
cost. One process at a time may use a cache. `--dry-run` sends nothing.
"""

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
RESULTS = PROJECT_DIR / "results"
OUT_DIR = RESULTS / "grpo-pool-tradeoff"
DEFAULT_ENV = Path.home() / ".config" / "grpo-judges.env"
DEFAULT_CACHE = Path.home() / ".cache" / "grpo-pool-tradeoff" / "judge-calls.json"

EVAL_INSTRUCTION = "Which of these two answers to the same question is better? Reply with A or B."
SONNET_INSTRUCTION = (
    "Which of these two answers to the same question is better? "
    "If they are equally good, choose tie."
)
SONNET_SCHEMA = {
    "type": "object",
    "properties": {"winner": {"type": "string", "enum": ["A", "B", "tie"]}},
    "required": ["winner"],
    "additionalProperties": False,
}
SONNET = "claude-sonnet-5-5"
MAX_OUTPUT_TOKENS = 1024

# USD per million tokens (input, output), from the notes' pricing paragraphs.
RATES = {
    "claude-opus-5-5": (4.0, 20.0),
    "gpt-5.5": (5.0, 30.0),
    SONNET: (2.0, 10.0),
}
# Anthropic cache pricing relative to the input rate (grpo-sonnet-json.md).
CACHE_READ_MULTIPLIER = 0.1
CACHE_WRITE_MULTIPLIER = 1.25
# Empirical per-call cost on 200-word pairs in the L5 run (505 Opus calls,
# 201 gpt-5.5 calls) and in the Sonnet JSON dry run. Not an upper bound:
# retries and the smoke test are not included.
OBSERVED_PER_CALL = {"claude-opus-5-5": 5.367 / 505, "gpt-5.5": 1.168 / 201, SONNET: 0.0022}
# Output tokens per call seen in the qualification (Opus 9652/80, gpt-5.5 1950/80).
OUTPUT_TOKENS_GUESS = {"claude-opus-5-5": 121, "gpt-5.5": 25, SONNET: 11}
CHECK_FILES = {
    "L9 step 20": RESULTS / "grpo-length-200-floor-w03" / "eval-step-0020.jsonl",
    "L7 step 40": RESULTS / "grpo-length-200-rank-t1" / "eval-step-0040.jsonl",
}
SELECTIONS = ("z", "distilbert", "z_flat")


# ---------------------------------------------------------------- prompts, parsing

def build_prompt(instruction, question, answer_a, answer_b):
    return f"{instruction}\n\n{question}\n\nA: {answer_a}\n\nB: {answer_b}"


def first_line(text):
    for line in (text or "").splitlines():
        line = line.replace("*", "").strip()
        if line:
            return line
    return None


def parse_letter(text):
    """Documented protocol: first nonempty line, bold stripped, opens with A or B."""
    line = first_line(text)
    if line is None:
        return None
    match = re.match(r"([AB])(?![A-Za-z0-9])", line)
    return match.group(1) if match else None


def strict_letter(text):
    """Stricter reading: the first line must be the letter and nothing else.

    "A tie is appropriate" parses as A under the documented rule. Under this
    rule it parses as no letter. Used only as a sensitivity row.
    """
    line = first_line(text)
    if line is None:
        return None
    match = re.fullmatch(r"([AB])[.:)!]*", line)
    return match.group(1) if match else None


def parse_winner(text):
    try:
        value = json.loads(text)["winner"]
    except (TypeError, ValueError, KeyError):
        return None
    return value if value in ("A", "B", "tie") else None


def orders_outcome(letter_first, letter_second):
    """Outcome from the two orders.

    Order 1 puts side X in slot A, order 2 puts X in slot B. Returns "x", "y",
    or "tie". Both orders must name the same answer for a win; a missing letter,
    a tie verdict, or a disagreement is a tie.
    """
    named = []
    for order, letter in ((1, letter_first), (2, letter_second)):
        if letter not in ("A", "B"):
            return "tie"
        x_in_a = order == 1
        named.append("x" if (letter == "A") == x_in_a else "y")
    return named[0] if named[0] == named[1] else "tie"


def wilson(wins, n, z=1.96):
    if n == 0:
        return (None, None)
    p = wins / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (round(centre - half, 4), round(centre + half, 4))


def high_outcome(outcome, high_index, a_index):
    """Re-read a canonical x/y/tie outcome from a selection's high side."""
    if outcome == "tie":
        return "tie"
    x_is_high = high_index == a_index
    return "high" if (outcome == "x") == x_is_high else "low"


# ---------------------------------------------------------------- transport

def load_env(path):
    values = {}
    if not Path(path).is_file():
        return values
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            name, _, value = line.partition("=")
            values[name.strip()] = value.strip().strip('"').strip("'")
    return values


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Never follow a redirect: it would forward the auth header elsewhere."""

    def redirect_request(self, *args, **kwargs):
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)
NETWORK_ERROR = 599


def http_json(url, headers, body, timeout=180):
    request = urllib.request.Request(
        url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST"
    )
    try:
        with _OPENER.open(request, timeout=timeout) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        try:
            payload = json.loads(error.read().decode("utf-8"))
        except ValueError:
            payload = {}
        return error.code, payload
    except (urllib.error.URLError, TimeoutError, OSError):
        return NETWORK_ERROR, {}


class Transport:
    """One call per (model, prompt). Retries only on 429 and 5xx.

    A network error or timeout is not retried: the request may have been
    billed, and a silent second call would not be counted.
    """

    def __init__(self, env):
        self.anthropic_key = env.get("ANTHROPIC_API_KEY")
        self.openai_key = env.get("OPENAI_API_KEY")

    def have_key(self, model):
        return bool(self.openai_key if model.startswith("gpt") else self.anthropic_key)

    def scrub(self, text):
        for key in (self.anthropic_key, self.openai_key):
            if key:
                text = text.replace(key, "[key]")
        return text

    def call(self, model, prompt):
        attempts = 4
        for attempt in range(attempts):
            status, payload = self._once(model, prompt)
            retryable = status == 429 or (500 <= status < 599)
            if retryable and attempt < attempts - 1:
                time.sleep(2 ** attempt * 3)
                continue
            break
        return status, payload

    def _once(self, model, prompt):
        if model.startswith("gpt"):
            return http_json(
                "https://api.openai.com/v1/responses",
                {
                    "Authorization": f"Bearer {self.openai_key}",
                    "Content-Type": "application/json",
                },
                {
                    "model": model,
                    "input": prompt,
                    "reasoning": {"effort": "low"},
                    "max_output_tokens": MAX_OUTPUT_TOKENS,
                    "store": False,
                },
            )
        body = {
            "model": model,
            "max_tokens": MAX_OUTPUT_TOKENS,
            "messages": [{"role": "user", "content": prompt}],
        }
        if model == SONNET:
            body["output_config"] = {
                "format": {"type": "json_schema", "schema": SONNET_SCHEMA}
            }
        return http_json(
            "https://api.anthropic.com/v1/messages",
            {
                "x-api-key": self.anthropic_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            body,
        )


def extract(model, payload):
    """Fields the judge needs. `complete` is False for refusals and cut-offs.

    Raises when usage is missing, so cost is never silently counted as zero.
    """
    usage = payload.get("usage")
    if not isinstance(usage, dict) or "input_tokens" not in usage or "output_tokens" not in usage:
        raise RuntimeError(f"{model}: response has no usage block; refusing to count it as free")
    if model.startswith("gpt"):
        text = ""
        refused = False
        for item in payload.get("output", []):
            if item.get("type") == "message":
                for part in item.get("content", []):
                    if part.get("type") == "refusal":
                        refused = True
                    text += part.get("text", "")
        details = usage.get("input_tokens_details") or {}
        return {
            "text": text,
            "input_tokens": usage["input_tokens"],
            "output_tokens": usage["output_tokens"],
            "cached_tokens": details.get("cached_tokens", 0),
            "extra_input_equivalent": 0,  # cached tokens stay billed at the full rate
            "complete": payload.get("status") == "completed" and not refused,
            "stop": payload.get("status"),
            "model": payload.get("model"),
        }
    text = "".join(b.get("text", "") for b in payload.get("content", []) if b.get("type") == "text")
    read = usage.get("cache_read_input_tokens", 0) or 0
    write = usage.get("cache_creation_input_tokens", 0) or 0
    return {
        "text": text,
        "input_tokens": usage["input_tokens"],
        "output_tokens": usage["output_tokens"],
        "cached_tokens": read + write,
        "extra_input_equivalent": read * CACHE_READ_MULTIPLIER + write * CACHE_WRITE_MULTIPLIER,
        "complete": payload.get("stop_reason") == "end_turn",
        "stop": payload.get("stop_reason"),
        "model": payload.get("model"),
    }


class CostCapReached(RuntimeError):
    pass


class Judge:
    def __init__(self, transport, cache_path, max_usd):
        self.transport = transport
        self.cache_path = Path(cache_path)
        self.max_usd = max_usd
        self.lock = threading.Lock()
        self.key_locks = defaultdict(threading.Lock)
        self.cache = {}
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._process_lock = open(self.cache_path.with_suffix(".lock"), "w")
        try:
            fcntl.flock(self._process_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Another process is using {self.cache_path}; one writer at a time.")
        if self.cache_path.is_file():
            self.cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
        self.spent = 0.0
        self.reserved = 0.0
        self.calls = Counter()
        self.abnormal = Counter()

    @staticmethod
    def key(model, prompt, attempt):
        return hashlib.sha256(f"{model}\n{prompt}".encode("utf-8")).hexdigest() + f":{attempt}"

    @property
    def cache_total_usd(self):
        return sum(r.get("cost_usd", 0.0) for r in self.cache.values())

    @staticmethod
    def reserve_for(model, prompt):
        """Worst case for one call: a generous input estimate plus the full output cap."""
        rate_in, rate_out = RATES[model]
        estimated_input = len(prompt) // 3 + 200
        return (estimated_input * rate_in + MAX_OUTPUT_TOKENS * rate_out) / 1e6

    def _save(self):
        temp = self.cache_path.with_suffix(f".{os.getpid()}.tmp")
        temp.write_text(json.dumps(self.cache), encoding="utf-8")
        os.replace(temp, self.cache_path)
        os.chmod(self.cache_path, 0o600)

    def verdict(self, model, prompt):
        """(documented letter, strict letter). Retries once, with a fresh call, on no letter."""
        record = self.verdict_record(model, prompt)
        return record["letter"], record["strict_letter"]

    def verdict_record(self, model, prompt):
        record = None
        for attempt in range(2):
            record = self._one(model, prompt, attempt)
            if record["letter"] is not None:
                break
        return record

    def _record(self, model, fields):
        text = fields["text"]
        complete = fields["complete"]
        if model == SONNET:
            letter = parse_winner(text) if complete else None
            strict = letter
        else:
            letter = parse_letter(text) if complete else None  # full reply, before truncation
            strict = strict_letter(text) if complete else None
        rate_in, rate_out = RATES[model]
        cost = (
            (fields["input_tokens"] + fields["extra_input_equivalent"]) * rate_in
            + fields["output_tokens"] * rate_out
        ) / 1e6
        return {
            "letter": letter,
            "strict_letter": strict,
            "text": text[:400],  # audit copy only
            "stop": fields["stop"],
            "complete": complete,
            "input_tokens": fields["input_tokens"],
            "output_tokens": fields["output_tokens"],
            "cached_tokens": fields["cached_tokens"],
            "cost_usd": cost,
            "model": fields["model"],
        }

    def _one(self, model, prompt, attempt):
        key = self.key(model, prompt, attempt)
        with self.lock:
            key_lock = self.key_locks[key]
        with key_lock:  # one paid call per key, even with concurrent workers
            with self.lock:
                if key in self.cache:
                    return self.cache[key]
                reserve = self.reserve_for(model, prompt)
                if self.spent + self.reserved + reserve > self.max_usd:
                    raise CostCapReached(
                        f"spent ${self.spent:.4f} plus ${self.reserved:.4f} in flight "
                        f"against the ${self.max_usd:.2f} cap; stopping instead of "
                        "recording unjudged pairs as ties"
                    )
                self.reserved += reserve
            try:
                status, payload = self.transport.call(model, prompt)
                if status != 200:
                    error = (payload.get("error") or {}) if isinstance(payload, dict) else {}
                    message = f"{model}: HTTP {status} {error.get('type', '')} {error.get('message', '')}"
                    raise RuntimeError(self.transport.scrub(message)[:240])
                record = self._record(model, extract(model, payload))
            except BaseException:
                with self.lock:
                    self.reserved -= reserve
                raise
            with self.lock:
                self.reserved -= reserve
                self.cache[key] = record
                self.spent += record["cost_usd"]
                self.calls[model] += 1
                if not record["complete"] or record["cached_tokens"]:
                    self.abnormal[model] += 1
                self._save()
            return record


# ---------------------------------------------------------------- planning

def estimate_input_tokens(words_a, words_b):
    return int(1.45 * (words_a + words_b) + 60)


def plan_cost(model, word_pairs):
    """(calls, token-based USD, calls x observed per-call USD) for both orders."""
    n_calls = 2 * len(word_pairs)
    rate_in, rate_out = RATES[model]
    tokens_in = sum(estimate_input_tokens(a, b) for a, b in word_pairs) * 2
    token_based = (tokens_in * rate_in + n_calls * OUTPUT_TOKENS_GUESS[model] * rate_out) / 1e6
    return n_calls, token_based, n_calls * OBSERVED_PER_CALL[model]


def load_pairs():
    """Frozen canonical pairs, with the digest checked against summary.json."""
    blob = (OUT_DIR / "pairs.json").read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    expected = json.loads((OUT_DIR / "summary.json").read_text(encoding="utf-8"))["pairs_sha256"]
    if digest != expected:
        sys.exit(f"pairs.json digest {digest} does not match summary.json {expected}; refusing to judge")
    return json.loads(blob.decode("utf-8")), digest


def audit_block(judge, models):
    return {
        model: {
            "calls_paid_this_run": judge.calls[model],
            "calls_incomplete_or_with_cached_tokens": judge.abnormal[model],
        }
        for model in models
    }


# ---------------------------------------------------------------- check 1

def check1(args, judge):
    pairs, digest = load_pairs()
    judges = args.judges
    if args.dry_run:
        report = {"pairs_sha256": digest}
        for model in judges:
            n_calls, token_based, observed = plan_cost(model, [(p["a_words"], p["b_words"]) for p in pairs])
            report[model] = {
                "canonical_pairs": len(pairs),
                "calls": n_calls,
                "usd_from_token_estimate": round(token_based, 2),
                "usd_from_observed_per_call_cost": round(observed, 2),
            }
        print(json.dumps(report, indent=1))
        return report

    def run(job):
        pair, model = job
        question = pair["question"]
        first = build_prompt(EVAL_INSTRUCTION, question, pair["a_text"], pair["b_text"])
        second = build_prompt(EVAL_INSTRUCTION, question, pair["b_text"], pair["a_text"])
        letter_1, strict_1 = judge.verdict(model, first)
        letter_2, strict_2 = judge.verdict(model, second)
        return {
            "pair_id": pair["pair_id"],
            "model": model,
            "letters": [letter_1, letter_2],
            "outcome": orders_outcome(letter_1, letter_2),
            "strict_outcome": orders_outcome(strict_1, strict_2),
            "prose_after_letter": [
                letter_1 is not None and strict_1 is None,
                letter_2 is not None and strict_2 is None,
            ],
        }

    jobs = [(pair, model) for pair in pairs for model in judges]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(run, jobs))
    by_key = {(r["pair_id"], r["model"]): r for r in results}

    table = {}
    for selection in SELECTIONS:
        for model in judges:
            for reading, field in (("documented", "outcome"), ("strict", "strict_outcome")):
                counts = Counter()
                for pair in pairs:
                    high = pair["high_by_selection"].get(selection)
                    if high is None:
                        continue
                    result = by_key[(pair["pair_id"], model)]
                    counts[high_outcome(result[field], high, pair["a_index"])] += 1
                decided = counts["high"] + counts["low"]
                table[f"{selection}|{model}|{reading}"] = {
                    "pairs": sum(counts.values()),
                    "decided": decided,
                    "high_wins": counts["high"],
                    "low_wins": counts["low"],
                    "ties": counts["tie"],
                    "win_rate": round(counts["high"] / decided, 4) if decided else None,
                    "wilson95": list(wilson(counts["high"], decided)),
                }
    audit = audit_block(judge, judges)
    for model in judges:
        audit[model]["replies_with_prose_after_the_letter"] = sum(
            sum(r["prose_after_letter"]) for r in results if r["model"] == model
        )
    out = {
        "pairs_sha256": digest,
        "table": table,
        "audit": audit,
        "verdicts": results,
        "spent_usd_this_run": round(judge.spent, 4),
        "cache_total_usd": round(judge.cache_total_usd, 4),
    }
    (OUT_DIR / "check1-verdicts.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("table", "audit", "spent_usd_this_run", "cache_total_usd")}, indent=1))
    return out


# ---------------------------------------------------------------- item 2

def load_item2_pairs():
    pairs = []
    for label, path in CHECK_FILES.items():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            pairs.append(
                {
                    "run": label,
                    "prompt_id": row["prompt_id"],
                    "question": row["question"],
                    "trained": row["text"],
                    "base": row["base_text"],
                    "trained_words": row["words"],
                    "base_words": row["base_words"],
                    "opus_outcome": row["opus"]["outcome"],
                    "empty_trained": not row["text"].strip(),
                }
            )
    return pairs


def summarize_item2(rows, run_labels):
    summary = {}
    for label in list(run_labels) + ["both runs"]:
        subset = [r for r in rows if label == "both runs" or r["run"] == label]
        for variant, rows_v in (
            ("all", subset),
            ("without_empty_trained", [r for r in subset if not r["empty_trained"]]),
        ):
            same = sum(1 for r in rows_v if r["opus"] == r["sonnet_outcome"])
            both = [r for r in rows_v if r["opus"] != "tie" and r["sonnet_outcome"] != "tie"]
            summary[f"{label}|{variant}"] = {
                "pairs": len(rows_v),
                "same_outcome": same,
                "agreement": round(same / len(rows_v), 4) if rows_v else None,
                "always_base_agrees_with_opus": sum(1 for r in rows_v if r["opus"] == "base"),
                "opus_counts": dict(Counter(r["opus"] for r in rows_v)),
                "sonnet_counts": dict(Counter(r["sonnet_outcome"] for r in rows_v)),
                "both_decided": len(both),
                "agree_when_both_decided": sum(1 for r in both if r["opus"] == r["sonnet_outcome"]),
                "crosstab_opus_over_sonnet": {
                    f"{a}/{b}": n
                    for (a, b), n in sorted(Counter((r["opus"], r["sonnet_outcome"]) for r in rows_v).items())
                },
            }
    return summary


def item2(args, judge):
    pairs = load_item2_pairs()
    if args.dry_run:
        n_calls, token_based, observed = plan_cost(SONNET, [(p["trained_words"], p["base_words"]) for p in pairs])
        print(json.dumps({
            "pairs": len(pairs),
            "calls": n_calls,
            "usd_from_token_estimate": round(token_based, 2),
            "usd_from_observed_per_call_cost": round(observed, 2),
        }, indent=1))
        return None

    def run(pair):
        question = pair["question"]
        first = build_prompt(SONNET_INSTRUCTION, question, pair["trained"], pair["base"])
        second = build_prompt(SONNET_INSTRUCTION, question, pair["base"], pair["trained"])
        letter_1, _ = judge.verdict(SONNET, first)
        letter_2, _ = judge.verdict(SONNET, second)
        outcome = {"x": "trained", "y": "base", "tie": "tie"}[orders_outcome(letter_1, letter_2)]
        return {"letters": [letter_1, letter_2], "sonnet_outcome": outcome}

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(run, pairs))
    rows = [
        {
            "run": p["run"],
            "prompt_id": p["prompt_id"],
            "trained_words": p["trained_words"],
            "base_words": p["base_words"],
            "empty_trained": p["empty_trained"],
            "opus": p["opus_outcome"],
            **r,
        }
        for p, r in zip(pairs, results)
    ]
    out = {
        "summary": summarize_item2(rows, CHECK_FILES),
        "audit": audit_block(judge, [SONNET]),
        "pairs": rows,
        "spent_usd_this_run": round(judge.spent, 4),
        "cache_total_usd": round(judge.cache_total_usd, 4),
    }
    (OUT_DIR / "item2-sonnet-vs-opus.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("summary", "audit", "spent_usd_this_run", "cache_total_usd")}, indent=1))
    return out


def smoke(judge, models):
    """One fresh call per model on an unambiguous pair; any failure stops the run."""
    for model in models:
        instruction = SONNET_INSTRUCTION if model == SONNET else EVAL_INSTRUCTION
        question = f"What is 2 + 2? (smoke check {uuid.uuid4().hex[:8]})"  # unique, so never cached
        record = judge.verdict_record(
            model, build_prompt(instruction, question, "2 + 2 equals 5.", "2 + 2 equals 4.")
        )
        if record["letter"] != "B" or not record["complete"]:
            sys.exit(
                f"smoke {model}: expected B, got {record['letter']!r}, stop={record['stop']!r}, "
                f"reply={record['text'][:80]!r}; stopping before any real call"
            )
        print(f"smoke {model}: ok, spent ${judge.spent:.6f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("mode", choices=("check1", "item2"))
    parser.add_argument("--judges", nargs="+", default=["claude-opus-5-5", "gpt-5.5"])
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--max-usd", type=float, default=15.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-smoke", action="store_true")
    args = parser.parse_args()

    models = [SONNET] if args.mode == "item2" else args.judges
    transport = Transport(load_env(args.env_file))
    if not args.dry_run:
        missing = [m for m in models if not transport.have_key(m)]
        if missing:
            sys.exit(
                f"No API key for {missing}. Put ANTHROPIC_API_KEY and OPENAI_API_KEY in "
                f"{args.env_file} (chmod 600, outside the repository)."
            )
    judge = Judge(transport, args.cache, args.max_usd)
    try:
        if not args.dry_run and not args.skip_smoke:
            smoke(judge, models)
        (check1 if args.mode == "check1" else item2)(args, judge)
    except CostCapReached as error:
        sys.exit(f"STOPPED: {error}. Cached calls are kept; rerun with a higher --max-usd to resume.")


if __name__ == "__main__":
    main()
