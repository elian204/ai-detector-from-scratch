#!/usr/bin/env python3
"""Judge frozen pairs with the evaluation judges, both orders, agreed pairs only.

Two modes.

  check1   Every canonical pair in `primary-pairs.json` and `pairs.json` is
           judged once by `claude-opus-5-5` and once by `gpt-5.5`, with the
           lower-indexed answer in slot A and then in slot B. A side wins only
           when both orders name it. Each set (primary; secondary under raw z,
           DistilBERT, flattened z) then reads that one verdict from its own
           high side. Win rate = high wins / (high wins + low wins), ties left
           out, with a Wilson 95% interval, split by whether the high answer is
           the longer or the shorter one. The pre-registered decision rule in
           `PLAN.md` is applied to the primary set.

  item2    The 100 evaluation pairs of L9 step 20 and L7 step 40, scored by
           the Sonnet JSON reward judge and by a fresh Opus run, both orders,
           against the Opus outcome stored in each eval file.

Both modes refuse to run unless `pairs.json`, `primary-pairs.json` and `PLAN.md`
match the hashes in `freeze.json`. The `--max-usd` cap counts every call ever
recorded in the cache.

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
import http.client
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
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "grpo-pool-tradeoff"
DEFAULT_LEDGER = DEFAULT_CACHE_DIR / "ledger.jsonl"
# The authorized budget. `--max-usd` may lower it, never raise it.
HARD_CAP_USD = 15.0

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
# Allowance for the wrapper around the prompt (role markers, the instructions a provider
# adds for structured output). An allowance, not a guarantee: real usage is counted on arrival.
REQUEST_OVERHEAD_TOKENS = 2000

# USD per million tokens (input, output), from the notes' pricing paragraphs.
RATES = {
    "claude-opus-5-5": (4.0, 20.0),
    "gpt-5.5": (5.0, 30.0),
    SONNET: (2.0, 10.0),
}
# Anthropic cache pricing relative to the input rate (grpo-sonnet-json.md).
CACHE_READ_MULTIPLIER = 0.1
CACHE_WRITE_MULTIPLIER = 2.0  # the 1-hour write rate, the larger of the two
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
CHECK1_JUDGES = ("claude-opus-5-5", "gpt-5.5")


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
UNREADABLE = 598  # the server answered 200 but the body could not be read
NETWORK_ERROR = 599
# Refused before any generation, so safe to retry and not billed: rate limit,
# bad gateway, unavailable, overloaded. Anything else that is not a readable
# 4xx may be a timeout after tokens were produced, so it is never retried and
# stays counted at its reservation (this covers 500, 504, 408 and the two codes above).
RETRYABLE_STATUSES = frozenset({429, 502, 503, 529})


def refused_unbilled(status):
    """True for an HTTP refusal we can read and that cannot have been billed."""
    return status in RETRYABLE_STATUSES or (400 <= status < 500 and status != 408)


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
    except (ValueError, http.client.HTTPException):
        return UNREADABLE, {}  # bad JSON, bad UTF-8, a cut-off body: the request was served
    except (urllib.error.URLError, TimeoutError, OSError):
        return NETWORK_ERROR, {}


class Transport:
    """One call per (model, prompt). Retries only on 429, 502, 503 and 529.

    A network error, a timeout (HTTP 408 or 504), a 500, or an unreadable 200 is
    not retried: the request may have been billed, and a silent second call
    would not be counted.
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
            retryable = status in RETRYABLE_STATUSES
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
        messages = []
        refused = False
        for item in payload.get("output", []):
            if item.get("type") == "message":
                block = ""
                for part in item.get("content", []):
                    if part.get("type") == "refusal":
                        refused = True
                    block += part.get("text", "")
                messages.append(block)
        text = messages[-1] if messages else ""  # the final message, not any commentary before it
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
    """Paid-call wrapper: a cache per freeze, a cumulative ledger, reserved spend.

    The cache is keyed by (namespace, model, prompt, attempt). The namespace
    covers the frozen files, the input files, the runner and the request
    configuration, so a verdict from before the freeze or from another protocol
    can never be reused.

    The ledger is a durable record of money at risk: a line is written before
    each request (its reservation), then settled to the real cost when the reply
    is read, or released if the provider refused the request. A request whose
    reply is lost, or whose process dies mid-call, stays on the ledger at its
    reservation.
    """

    def __init__(self, transport, cache_path, max_usd, *, namespace="", ledger_path=None):
        if not (isinstance(max_usd, (int, float)) and math.isfinite(max_usd) and max_usd > 0):
            raise ValueError(f"the cost cap must be a finite positive number, got {max_usd!r}")
        self.transport = transport
        self.cache_path = Path(cache_path)
        self.namespace = namespace
        self.max_usd = min(float(max_usd), HARD_CAP_USD)
        self.lock = threading.Lock()
        self.key_locks = defaultdict(threading.Lock)
        self.cache = {}
        self.ledger_path = Path(ledger_path) if ledger_path else DEFAULT_LEDGER
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        # One process at a time may spend against a ledger, whatever cache it uses.
        self._ledger_lock = open(self.ledger_path.with_suffix(".lock"), "w")
        self._process_lock = open(self.cache_path.with_suffix(".lock"), "w")
        for handle, path in ((self._ledger_lock, self.ledger_path), (self._process_lock, self.cache_path)):
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                self.close()
                raise SystemExit(f"Another process is using {path}; one writer at a time.")
        if self.cache_path.is_file():
            self.cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
        ledger_total = 0.0
        settled_here = set()
        if self.ledger_path.is_file():
            for line in self.ledger_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    entry = json.loads(line)
                    ledger_total += entry["cost_usd"]
                    if entry.get("kind") == "settle" and entry.get("ns") == self.namespace and entry.get("key"):
                        settled_here.add(entry["key"])
        # A verdict is saved to the cache before the ledger settles it, so every
        # settled call must still be in the cache. A missing one means the cache
        # was edited or deleted, which would let a verdict be re-rolled.
        lost = sorted(settled_here - set(self.cache))
        if lost:
            self.close()
            raise SystemExit(
                f"{len(lost)} call(s) the ledger records as paid are missing from {self.cache_path}; "
                "refusing to continue, because re-judging them could change a verdict"
            )
        cache_total = sum(r.get("cost_usd", 0.0) for r in self.cache.values())
        self.baseline = max(ledger_total, cache_total)  # everything spent or at risk before this run
        self.spent = 0.0
        self.reserved = 0.0
        self.calls = Counter()
        self.abnormal = Counter()

    def close(self):
        for handle in (getattr(self, "_process_lock", None), getattr(self, "_ledger_lock", None)):
            if handle is not None and not handle.closed:
                handle.close()  # closing releases the flock

    def key(self, model, prompt, attempt):
        digest = hashlib.sha256(f"{self.namespace}\n{model}\n{prompt}".encode("utf-8")).hexdigest()
        return f"{digest}:{attempt}"

    @property
    def cache_total_usd(self):
        return sum(r.get("cost_usd", 0.0) for r in self.cache.values())

    @property
    def total_spent_usd(self):
        """Everything spent or at risk under the cap, this run and before it."""
        return self.baseline + self.spent

    @staticmethod
    def reserve_for(model, prompt):
        """Allowance for one call: prompt bytes, a wrapper allowance, the full output cap.

        A token is at least one byte, so the UTF-8 byte count bounds the prompt
        tokens. The wrapper allowance covers role markers and the instructions
        a provider adds for structured output; it is an allowance, not a
        guarantee, which is why the real billed usage is counted the moment the
        reply arrives. The output is bounded by the output cap, which includes
        reasoning tokens for gpt-5.5.
        """
        rate_in, rate_out = RATES[model]
        input_tokens = len(prompt.encode("utf-8")) + REQUEST_OVERHEAD_TOKENS
        return (input_tokens * rate_in + MAX_OUTPUT_TOKENS * rate_out) / 1e6

    def _save(self):
        temp = self.cache_path.with_suffix(f".{os.getpid()}.tmp")
        temp.write_text(json.dumps(self.cache), encoding="utf-8")
        os.replace(temp, self.cache_path)
        os.chmod(self.cache_path, 0o600)

    def _ledger(self, model, cost, kind, key=None):
        entry = {"t": round(time.time(), 1), "model": model, "cost_usd": cost, "kind": kind,
                 "ns": self.namespace, "key": key}
        with self.ledger_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(entry) + "\n")
            file.flush()
            os.fsync(file.fileno())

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
            "requested": model,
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
                if self.total_spent_usd + self.reserved + reserve > self.max_usd:
                    raise CostCapReached(
                        f"${self.total_spent_usd:.4f} spent or at risk plus ${self.reserved:.4f} "
                        f"in flight and a ${reserve:.4f} reservation against the "
                        f"${self.max_usd:.2f} cap; stopping instead of recording unjudged pairs as ties"
                    )
                self.reserved += reserve
                self._ledger(model, reserve, "pending", key)  # durable before the request leaves
            # From here until the provider answers with a refusal, the request may be billed.
            billing_unknown = True
            try:
                status, payload = self.transport.call(model, prompt)
                if status != 200 and refused_unbilled(status):
                    billing_unknown = False  # a refusal we could read, before any generation: not billed
                if status != 200:
                    error = (payload.get("error") or {}) if isinstance(payload, dict) else {}
                    message = f"{model}: HTTP {status} {error.get('type', '')} {error.get('message', '')}"
                    raise RuntimeError(self.transport.scrub(message)[:240])
                record = self._record(model, extract(model, payload))
                billing_unknown = False
            except BaseException:
                with self.lock:
                    self.reserved -= reserve
                    if billing_unknown:
                        self.spent += reserve  # stays on the ledger at its reservation
                    else:
                        self._ledger(model, -reserve, "release", key)
                raise
            with self.lock:
                self.reserved -= reserve
                self.cache[key] = record
                self.spent += record["cost_usd"]
                self.calls[model] += 1
                if not record["complete"] or record["cached_tokens"]:
                    self.abnormal[model] += 1
                self._save()  # the verdict is durable first; if the process dies before the
                # settle line below, the call stays counted at its reservation and is never lost
                self._ledger(model, record["cost_usd"] - reserve, "settle", key)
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


# ---------------------------------------------------------------- freeze, pairs

FREEZE_FILE = OUT_DIR / "freeze.json"
FROZEN_FILES = ("pairs.json", "primary-pairs.json", "PLAN.md")
RUNNER_FILE = Path(__file__).resolve()
# Input files the freeze must pin: the pool scores and the two evaluation files.
EXPECTED_INPUTS = tuple(
    sorted(
        {"results/grpo-pool-tradeoff/pool-scores.json"}
        | {str(path.relative_to(PROJECT_DIR)) for path in CHECK_FILES.values()}
    )
)
LAYOUT_TAG = "instruction, blank line, question, blank line, 'A: ...', blank line, 'B: ...'"


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_freeze():
    """Check the freeze and return what it pins. One read per file, then check.

    Refuses to run unless the pair lists and the plan match `freeze.json`, every
    required input file (pool scores, the two evaluation files) is pinned and
    unchanged, and this runner is the runner that was frozen. The returned
    dictionary carries the verified bytes, so callers parse what was hashed.
    """
    if not FREEZE_FILE.is_file():
        sys.exit(f"{FREEZE_FILE} is missing; freeze the pairs and the plan before any verdict")
    manifest = json.loads(FREEZE_FILE.read_text(encoding="utf-8"))
    frozen = manifest["sha256"]
    contents = {}
    for name in FROZEN_FILES:
        data = (OUT_DIR / name).read_bytes()
        actual = hashlib.sha256(data).hexdigest()
        if frozen.get(name) != actual:
            sys.exit(f"{name} does not match freeze.json ({actual[:12]} vs {str(frozen.get(name))[:12]}); refusing to judge")
        contents[name] = data
    listed = manifest.get("inputs_sha256", {})
    missing = [name for name in EXPECTED_INPUTS if name not in listed]
    if missing:
        sys.exit(f"freeze.json does not pin the required input files {missing}; refusing to judge")
    inputs = {}
    for relative, expected in listed.items():
        data = (PROJECT_DIR / relative).read_bytes()
        actual = hashlib.sha256(data).hexdigest()
        if actual != expected:
            sys.exit(f"input {relative} changed since the freeze ({actual[:12]} vs {expected[:12]}); refusing to judge")
        inputs[relative] = data
    runner = sha256_file(RUNNER_FILE)
    if manifest.get("runner_sha256") != runner:
        sys.exit(
            f"judge_pairs.py changed since the freeze ({runner[:12]} vs {str(manifest.get('runner_sha256'))[:12]}); "
            "re-freeze before any verdict exists, or restore the frozen runner"
        )
    return {
        "sha256": frozen,
        "inputs_sha256": listed,
        "runner_sha256": runner,
        "contents": contents,
        "inputs": inputs,
    }


def protocol_namespace(info):
    """Identifies this freeze, its inputs, the runner and the request configuration.

    It prefixes every cache key, so a response obtained under anything else can
    never be reused as one obtained under this freeze.
    """
    config = {
        "frozen": info["sha256"],
        "inputs": info["inputs_sha256"],
        "runner": info["runner_sha256"],
        "instructions": [EVAL_INSTRUCTION, SONNET_INSTRUCTION],
        "schema": SONNET_SCHEMA,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "gpt_reasoning_effort": "low",
        "layout": LAYOUT_TAG,
    }
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def load_pairs(info=None):
    """Canonical pairs from both frozen files, merged by physical pair."""
    info = info or verify_freeze()
    merged = {}
    for name in ("pairs.json", "primary-pairs.json"):
        for pair in json.loads(info["contents"][name].decode("utf-8")):
            current = merged.get(pair["pair_id"])
            if current is None:
                merged[pair["pair_id"]] = {**pair, "high_by_selection": dict(pair["high_by_selection"])}
                continue
            for field in ("question", "a_index", "b_index", "a_text", "b_text", "a_words", "b_words"):
                if current[field] != pair[field]:
                    sys.exit(f"pair {pair['pair_id']} has conflicting {field} in the two frozen files")
            current["high_by_selection"].update(pair["high_by_selection"])
            for key in ("high_passes_distilbert", "high_passes_z_flat", "scores"):
                if key in pair:
                    current[key] = pair[key]
    return [merged[key] for key in sorted(merged)], info


def pair_breakdown(letters):
    """Why a pair did or did not count: decided, orders_disagree, tie_verdict, missing_letter."""
    if any(letter is None for letter in letters):
        return "missing_letter"
    if any(letter == "tie" for letter in letters):
        return "tie_verdict"
    return "orders_disagree" if orders_outcome(*letters) == "tie" else "decided"


def git_head():
    import subprocess

    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_DIR, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


# ---------------------------------------------------------------- statistics

def summarize_counts(counts):
    decided = counts["high"] + counts["low"]
    low_ci, high_ci = wilson(counts["high"], decided)
    return {
        "pairs": sum(counts.values()),
        "decided": decided,
        "high_wins": counts["high"],
        "low_wins": counts["low"],
        "ties": counts["tie"],
        "win_rate": round(counts["high"] / decided, 4) if decided else None,
        "wilson95": [low_ci, high_ci],
    }


def side_words(pair, high_index):
    """(high words, low words) for a pair read from a given high side."""
    if high_index == pair["a_index"]:
        return pair["a_words"], pair["b_words"]
    return pair["b_words"], pair["a_words"]


def tally_set(members, outcome_of):
    """Counts, length control, and mean word difference for one set and one judge.

    `members` is a list of (pair, high_index). `outcome_of(pair)` is the
    canonical x/y/tie outcome of that pair.
    """
    overall = Counter()
    by_length = {"high_longer": Counter(), "high_shorter": Counter(), "equal_length": Counter()}
    diffs, decided_diffs = [], []
    for pair, high_index in members:
        outcome = high_outcome(outcome_of(pair), high_index, pair["a_index"])
        high_words, low_words = side_words(pair, high_index)
        kind = "high_longer" if high_words > low_words else "high_shorter" if high_words < low_words else "equal_length"
        overall[outcome] += 1
        by_length[kind][outcome] += 1
        diffs.append(high_words - low_words)
        if outcome != "tie":
            decided_diffs.append(high_words - low_words)
    mean = lambda values: round(sum(values) / len(values), 2) if values else None  # noqa: E731
    return {
        **summarize_counts(overall),
        "length_control": {kind: summarize_counts(c) for kind, c in by_length.items()},
        "mean_word_difference_high_minus_low": mean(diffs),
        "mean_word_difference_among_decided": mean(decided_diffs),
    }


def classify_primary(win_rate, wilson_high):
    """The pre-registered decision rule, for one judge on the primary set."""
    if win_rate is None:
        return "inconclusive"
    if win_rate >= 0.45:
        return "no meaningful penalty"
    if win_rate <= 0.35 and wilson_high is not None and wilson_high < 0.5:
        return "penalty"
    return "inconclusive"


def combine_labels(labels):
    """Shared label if every judge agrees, else inconclusive."""
    unique = set(labels)
    return unique.pop() if len(unique) == 1 else "inconclusive (judges differ)"


def cohens_kappa(rows, first, second, labels=("trained", "base", "tie")):
    n = len(rows)
    if n == 0:
        return None
    observed = sum(1 for r in rows if r[first] == r[second]) / n
    count_first = Counter(r[first] for r in rows)
    count_second = Counter(r[second] for r in rows)
    expected = sum(count_first[label] * count_second[label] for label in labels) / (n * n)
    if expected == 1:
        return None
    return round((observed - expected) / (1 - expected), 4)


# ---------------------------------------------------------------- model ids

# Ids the judges returned in October (grpo-eval-judge-qualification.md and
# grpo-sonnet-json.md). Any other returned id is flagged, not rejected.
EXPECTED_MODEL_IDS = {
    "claude-opus-5-5": "claude-opus-5-5",
    "gpt-5.5": "gpt-5.5-2026-04-23",
    SONNET: "claude-sonnet-5-5",
}


def model_id_report(judge):
    seen = defaultdict(Counter)
    for record in judge.cache.values():
        seen[record.get("requested", "?")][record.get("model")] += 1
    report = {}
    for requested, counts in sorted(seen.items()):
        expected = EXPECTED_MODEL_IDS.get(requested)
        report[requested] = {
            "returned_ids": dict(counts),
            "october_id": expected,
            "differs_from_october": sorted(str(i) for i in counts if i != expected),
        }
    return report


def audit_block(judge, models):
    return {
        model: {
            "calls_paid_this_run": judge.calls[model],
            "calls_incomplete_or_with_cached_tokens": judge.abnormal[model],
        }
        for model in models
    }


# ---------------------------------------------------------------- check 1

def check1(args, judge, info=None):
    pairs, info = load_pairs(info)
    judges = list(CHECK1_JUDGES)
    if args.dry_run:
        report = {"frozen_sha256": info["sha256"], "canonical_pairs": len(pairs)}
        for model in judges:
            n_calls, token_based, observed = plan_cost(model, [(p["a_words"], p["b_words"]) for p in pairs])
            report[model] = {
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
        rec_1 = judge.verdict_record(model, first)
        rec_2 = judge.verdict_record(model, second)
        letter_1, strict_1 = rec_1["letter"], rec_1["strict_letter"]
        letter_2, strict_2 = rec_2["letter"], rec_2["strict_letter"]
        return {
            "pair_id": pair["pair_id"],
            "model": model,
            "returned_models": [rec_1["model"], rec_2["model"]],
            "complete": [rec_1["complete"], rec_2["complete"]],
            "letters": [letter_1, letter_2],
            "breakdown": pair_breakdown([letter_1, letter_2]),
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

    def members(selection, keep=lambda p: True):
        return [(p, p["high_by_selection"][selection]) for p in pairs if selection in p["high_by_selection"] and keep(p)]

    sets = {
        "primary": members("primary"),
        "primary_high_passes_distilbert": members("primary", lambda p: p.get("high_passes_distilbert") is True),
        "primary_high_fails_distilbert": members("primary", lambda p: p.get("high_passes_distilbert") is False),
        "secondary_z": members("z"),
        "secondary_distilbert": members("distilbert"),
        "secondary_z_flat": members("z_flat"),
    }
    table = {}
    for set_name, set_members in sets.items():
        for model in judges:
            for reading, field in (("documented", "outcome"), ("strict", "strict_outcome")):
                table[f"{set_name}|{model}|{reading}"] = tally_set(
                    set_members, lambda p, m=model, f=field: by_key[(p["pair_id"], m)][f]
                )
    decision = {}
    for model in judges:
        entry = table[f"primary|{model}|documented"]
        decision[model] = {
            "win_rate": entry["win_rate"],
            "wilson95": entry["wilson95"],
            "decided": entry["decided"],
            "label": classify_primary(entry["win_rate"], entry["wilson95"][1]),
        }
    decision["combined"] = combine_labels([decision[m]["label"] for m in judges])

    audit = audit_block(judge, judges)
    for model in judges:
        audit[model]["replies_with_prose_after_the_letter"] = sum(
            sum(r["prose_after_letter"]) for r in results if r["model"] == model
        )
        audit[model]["pairs_by_why"] = dict(Counter(r["breakdown"] for r in results if r["model"] == model))
    out = {
        "frozen_sha256": info["sha256"],
        "runner_sha256": info["runner_sha256"],
        "git_head": git_head(),
        "judge_pairs_sha256": sha256_file(Path(__file__)),
        "set_sizes": {name: len(m) for name, m in sets.items()},
        "table": table,
        "primary_decision_rule": decision,
        "audit": audit,
        "model_ids": model_id_report(judge),
        "verdicts": results,
        "namespace": judge.namespace,
        "spent_usd_this_run": round(judge.spent, 4),
        "total_spent_usd_under_the_cap": round(judge.total_spent_usd, 4),
        "cache_total_usd": round(judge.cache_total_usd, 4),
    }
    (OUT_DIR / "check1-verdicts.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("set_sizes", "primary_decision_rule", "audit", "model_ids", "spent_usd_this_run", "total_spent_usd_under_the_cap", "cache_total_usd")}, indent=1))
    return out


# ---------------------------------------------------------------- item 2

ITEM2_JUDGES = ((SONNET, SONNET_INSTRUCTION), ("claude-opus-5-5", EVAL_INSTRUCTION))


def load_item2_pairs(verified_inputs):
    """The 100 evaluation pairs, parsed from the bytes that were hashed at the freeze."""
    pairs = []
    for label, path in CHECK_FILES.items():
        data = verified_inputs[str(Path(path).relative_to(PROJECT_DIR))]
        for line in data.decode("utf-8").splitlines():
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
                    "opus_stored": row["opus"]["outcome"],
                    "empty_trained": not row["text"].strip(),
                }
            )
    return pairs


def trained_rate(rows, who):
    counts = Counter(r[who] for r in rows)
    decided = counts["trained"] + counts["base"]
    low_ci, high_ci = wilson(counts["trained"], decided)
    return {
        "trained_wins": counts["trained"],
        "base_wins": counts["base"],
        "ties": counts["tie"],
        "decided": decided,
        "trained_win_rate": round(counts["trained"] / decided, 4) if decided else None,
        "wilson95": [low_ci, high_ci],
    }


def agreement(rows, first, second):
    same = sum(1 for r in rows if r[first] == r[second])
    return {
        "same_outcome": same,
        "pairs": len(rows),
        "agreement": round(same / len(rows), 4) if rows else None,
        "cohens_kappa_3_class": cohens_kappa(rows, first, second),
    }


def summarize_item2(rows, run_labels):
    """Primary variants exclude the empty L9 answer; the other variant keeps it."""
    summary = {}
    for label in list(run_labels) + ["both runs"]:
        subset = [r for r in rows if label == "both runs" or r["run"] == label]
        for variant, rows_v in (
            ("primary_without_empty_trained_answer", [r for r in subset if not r["empty_trained"]]),
            ("with_empty_trained_answer", subset),
        ):
            summary[f"{label}|{variant}"] = {
                "pairs": len(rows_v),
                "trained_win_rate": {who: trained_rate(rows_v, who) for who in ("sonnet", "opus_fresh", "opus_stored")},
                "agreement": {
                    "sonnet_vs_opus_stored": agreement(rows_v, "sonnet", "opus_stored"),
                    "sonnet_vs_opus_fresh": agreement(rows_v, "sonnet", "opus_fresh"),
                    "opus_fresh_vs_opus_stored_NOISE_CEILING": agreement(rows_v, "opus_fresh", "opus_stored"),
                },
                "always_base_agrees_with_stored_opus": sum(1 for r in rows_v if r["opus_stored"] == "base"),
                "crosstab_stored_opus_over_sonnet": {
                    f"{a}/{b}": n for (a, b), n in sorted(Counter((r["opus_stored"], r["sonnet"]) for r in rows_v).items())
                },
                "crosstab_stored_opus_over_fresh_opus": {
                    f"{a}/{b}": n for (a, b), n in sorted(Counter((r["opus_stored"], r["opus_fresh"]) for r in rows_v).items())
                },
            }
    return summary


def item2(args, judge, info=None):
    info = info or verify_freeze()
    pairs = load_item2_pairs(info["inputs"])
    if args.dry_run:
        report = {}
        for model, _ in ITEM2_JUDGES:
            n_calls, token_based, observed = plan_cost(model, [(p["trained_words"], p["base_words"]) for p in pairs])
            report[model] = {
                "pairs": len(pairs),
                "calls": n_calls,
                "usd_from_token_estimate": round(token_based, 2),
                "usd_from_observed_per_call_cost": round(observed, 2),
            }
        print(json.dumps(report, indent=1))
        return report

    def run(pair):
        question = pair["question"]
        result = {}
        for model, instruction in ITEM2_JUDGES:
            first = build_prompt(instruction, question, pair["trained"], pair["base"])
            second = build_prompt(instruction, question, pair["base"], pair["trained"])
            rec_1 = judge.verdict_record(model, first)
            rec_2 = judge.verdict_record(model, second)
            letters = [rec_1["letter"], rec_2["letter"]]
            outcome = {"x": "trained", "y": "base", "tie": "tie"}[orders_outcome(*letters)]
            name = "sonnet" if model == SONNET else "opus_fresh"
            result[name] = outcome
            result[f"{name}_letters"] = letters
            result[f"{name}_returned_models"] = [rec_1["model"], rec_2["model"]]
            result[f"{name}_breakdown"] = pair_breakdown(letters)
        return result

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(run, pairs))
    rows = [
        {
            "run": p["run"],
            "prompt_id": p["prompt_id"],
            "trained_words": p["trained_words"],
            "base_words": p["base_words"],
            "empty_trained": p["empty_trained"],
            "opus_stored": p["opus_stored"],
            **r,
        }
        for p, r in zip(pairs, results)
    ]
    audit = audit_block(judge, [m for m, _ in ITEM2_JUDGES])
    for model, name in ((SONNET, "sonnet"), ("claude-opus-5-5", "opus_fresh")):
        audit[model]["pairs_by_why"] = dict(Counter(r[f"{name}_breakdown"] for r in rows))
    out = {
        "runner_sha256": info["runner_sha256"],
        "git_head": git_head(),
        "summary": summarize_item2(rows, CHECK_FILES),
        "audit": audit,
        "model_ids": model_id_report(judge),
        "pairs": rows,
        "namespace": judge.namespace,
        "spent_usd_this_run": round(judge.spent, 4),
        "total_spent_usd_under_the_cap": round(judge.total_spent_usd, 4),
        "cache_total_usd": round(judge.cache_total_usd, 4),
    }
    (OUT_DIR / "item2-sonnet-vs-opus.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("summary", "audit", "model_ids", "spent_usd_this_run", "total_spent_usd_under_the_cap", "cache_total_usd")}, indent=1))
    return out


def smoke(judge, models):
    """One fresh call per model on an unambiguous pair; any failure stops the run."""
    for model in models:
        instruction = SONNET_INSTRUCTION if model == SONNET else EVAL_INSTRUCTION
        question = f"What is 2 + 2? (smoke check {uuid.uuid4().hex[:8]})"  # unique, so never cached
        # A single attempt, and the reply must be the letter and nothing else.
        record = judge._one(
            model, build_prompt(instruction, question, "2 + 2 equals 5.", "2 + 2 equals 4."), 0
        )
        flag = "" if record["model"] == EXPECTED_MODEL_IDS[model] else f"  FLAG: October id was {EXPECTED_MODEL_IDS[model]!r}"
        if record["strict_letter"] != "B" or not record["complete"]:
            sys.exit(
                f"smoke {model}: expected a clean B, got {record['strict_letter']!r}, stop={record['stop']!r}, "
                f"reply={record['text'][:80]!r}; stopping before any real call"
            )
        print(f"smoke {model}: ok, returned id {record['model']!r}{flag}, spent ${judge.spent:.6f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("mode", choices=("check1", "item2"))
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV)
    parser.add_argument("--max-usd", type=float, default=HARD_CAP_USD, help=f"may lower the ${HARD_CAP_USD:.0f} hard cap, never raise it; counts every paid call in the ledger")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    models = [m for m, _ in ITEM2_JUDGES] if args.mode == "item2" else list(CHECK1_JUDGES)
    run = check1 if args.mode == "check1" else item2
    info = verify_freeze()
    if args.dry_run:  # no cache, no ledger, no network, nothing written
        run(args, None, info)
        return
    transport = Transport(load_env(args.env_file))
    missing = [m for m in models if not transport.have_key(m)]
    if missing:
        sys.exit(
            f"No API key for {missing}. Put ANTHROPIC_API_KEY and OPENAI_API_KEY in "
            f"{args.env_file} (chmod 600, outside the repository)."
        )
    namespace = protocol_namespace(info)
    try:
        judge = Judge(
            transport, DEFAULT_CACHE_DIR / f"judge-calls-{namespace}.json", args.max_usd, namespace=namespace
        )
    except ValueError as error:
        sys.exit(str(error))
    try:
        print("projected cost before any paid call:", flush=True)
        run(argparse.Namespace(**{**vars(args), "dry_run": True}), None, info)
        print(f"already spent or at risk under the ${judge.max_usd:.2f} cap: ${judge.total_spent_usd:.4f}", flush=True)
        smoke(judge, models)
        run(args, judge, info)
    except CostCapReached as error:
        sys.exit(f"STOPPED: {error}. Cached calls are kept; rerun to resume.")
    finally:
        judge.close()


if __name__ == "__main__":
    main()
