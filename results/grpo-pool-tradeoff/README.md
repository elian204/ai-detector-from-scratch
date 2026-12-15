# Pool trade-off check

No training. Two checks were asked for. The scoring, the pair building, the plan and the freeze are done. **No judge has been called**, because this environment has no Anthropic or OpenAI key (no key variable, no env file; the earlier keys were read from a local file that was deleted after use). Nothing in the judged tables exists yet, and none of it is guessed. The current plan is in the Stage 1 section below and in `PLAN.md`; the sections before it describe the first, literal pass.

1. Is the quality/detector trade-off already present in base samples? For each prompt, the highest-z and lowest-z answers of the 8 base-pool answers, within ±20% in word count, judged by `claude-opus-5-5` and `gpt-5.5`, both orders, agreeing verdicts only.
2. Score the L9 step-20 and L7 step-40 evaluation pairs with the Sonnet JSON reward judge, both orders, and report Sonnet against Opus pair by pair.

## What is in this folder

| file | what |
| --- | --- |
| `pool-scores.json` | z, whitespace-flattened z, DistilBERT P(human), word count for all 1,440 pool answers |
| `pairs.json` | the 103 frozen literal pairs (secondary set), with answer texts |
| `primary-pairs.json` | the 70 primary pairs, with answer texts and the DistilBERT mark |
| `stage1-summary.json` | joint pass counts, word-count quartiles, primary-set statistics |
| `PLAN.md`, `freeze.json` | the plan, and the hashes that freeze it |
| `summary.json` | validation, pair counts, length statistics, sigmoid(z) > 0.5 counts, pair digest |
| code | `scripts/21_pool-tradeoff/` (`score_pools.py`, `stage1_prepare.py`, `freeze_plan.py`, `judge_pairs.py`); tests in `tests/test_pool_tradeoff.py` (128 pass) |

## Data and scorer

The pools are the 8 frozen-base answers per prompt behind the 200-word L runs: `results/grpo-length-200/train-pool.jsonl` (80 prompts) and `eval-pool.jsonl` (100 prompts), 180 prompts and 1,440 answers. `base-pool.jsonl` is the 20-prompt dry-run pool; every row is also in the eval pool, so it adds nothing.

z is the raw human-class logit (index 0) of the frozen `qwen3-variable` detector, before the saved temperature. The scorer was checked against the values the L runs stored for their matched base answers (`base_z`, `base_distilbert`, 150 answers):

| | max error | mean error |
| --- | ---: | ---: |
| z = logit[0] | 0.117 | 0.013 |
| logit[0] - logit[1] | 9.31 | 6.54 |
| logit[1] | 16.84 | 11.82 |
| DistilBERT P(human) | 1.2e-6 | |

The stored z values are bf16 numbers. A rescore does not reproduce them bit for bit on GPU or on CPU (CPU: 9 of 20 answers differed, by up to 0.043), so bf16 kernel and batching noise of about 0.1 is expected. The check accepts that and rejects a wrong logit. An earlier version demanded 0.05 and stopped, which is how this was found.

## How many pool answers per prompt have sigmoid(z) > 0.5

sigmoid(z) > 0.5 means z > 0. Of 1,440 answers, **174 (12.1%)** pass, a mean of 0.97 per prompt. **In 89 of 180 prompts no pool answer passes.**

| answers over threshold in a prompt | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| z (original text) | 89 | 44 | 31 | 7 | 2 | 3 | 4 | 0 | 0 |
| z (whitespace flattened) | 67 | 40 | 33 | 18 | 11 | 4 | 2 | 4 | 1 |
| DistilBERT P(human) > 0.5 | 51 | 54 | 32 | 19 | 9 | 10 | 4 | 1 | 0 |

Flattening whitespace alone moves the count from 174 to 272 answers, which agrees with the typography note: the Qwen3 detector reads layout.

## The ±20% rule removes most prompts

Pairs are (highest, lowest) of the 8 answers under each score. A pair is kept when the longer answer has at most 1.2 times the words of the shorter. Ties for the top go to the highest pool index and ties for the bottom to the lowest.

| selection | pairs kept of 180 | skipped, length | extreme tied | an extreme within 0.25 of its neighbour |
| --- | ---: | ---: | ---: | ---: |
| raw z | **36** | 144 | 1 | 21 (16 lowest, 6 highest) |
| DistilBERT | **41** | 139 | 0 | n/a |
| flattened z | **51** | 129 | 4 | 32 (21 lowest, 14 highest) |

The selections share some physical pairs, so there are **103 unique pairs**. Each is judged once, and each selection reads the one verdict from its own high side.

Why so few survive, from the saved scores:

- Within a prompt, z falls as the answer gets longer: mean Spearman correlation of z with word count is **-0.34** over 180 prompts. DistilBERT is -0.09 and flattened z +0.02.
- The highest-z answer is the longer of the two extremes in only **40 of 180** prompts for z (79 for DistilBERT, 102 for flattened z).
- The median length ratio between the two extremes is 1.70 for z, 1.56 for DistilBERT, 1.50 for flattened z.

So the length rule removes the largest confound, and it leaves n = 36 for z. A Wilson 95% interval on 36 decided pairs is about ±16 points before ties are removed, and ties will remove some.

A second caveat for raw z: in the 36 retained pairs the lowest answer is within 0.25 of the next-lowest in 16, the highest is within 0.25 of the next-highest in 6, and 21 pairs have at least one such near-tie (flattened z: 21, 14 and 32 of 51). Most pool answers sit far down the human logit: 73% of all 1,440 have z below -4, and the chosen lowest answers have a median z of -6.7. So "the lowest z" is usually one of several near-equal answers, and which one is picked could change under a bf16 rescore. The contrast between a pair's two sides is real; the identity of the low side is not stable.

The frozen pair set is `pairs.json`, SHA-256 `ce336482604b3ae9b913fa4f7b4ee015c58eb4b4bc4ea0773520921a31eb9494`. `judge_pairs.py` refuses to run if the file does not match `summary.json`.

## Item 2: what the stored files already show

Both evaluation files hold 50 pairs with Opus's outcome per pair. The counts are identical in the two runs: **13 trained wins, 35 base wins, 2 ties**. A judge that always said "base" would therefore agree with Opus on 35 of 50 (70%) in either run, so a raw agreement figure has to be read against that. L9 contains one **empty trained answer** (`validation-00018`, 0 words). L7's trained answers average 263.6 words against 217.3 for base; L9's average 182.8 against 174.3. The judge script reports agreement with and without the empty answer, the always-base baseline, and the Opus/Sonnet crosstab.

## Stage 1 and item 2: free analyses, the plan, and the freeze

Status: **scored, planned, frozen, hashed. No judge has run, because the key file is not in place yet.** Spent: **$0**.

### (a) Joint pass counts, no judge

Passing means sigmoid(z) > 0.5 (z > 0), flattened z > 0, DistilBERT P(human) > 0.5. Joint means both detectors pass.

| scorer | answers passing | prompts with at least one passing answer |
| --- | --- | --- |
| raw z | 174 of 1440 (12.1%) | 91 of 180 |
| flattened z | 272 of 1440 (18.9%) | 113 of 180 |
| DistilBERT | 292 of 1440 (20.3%) | 129 of 180 |
| raw z and DistilBERT | 136 of 1440 (9.4%) | 84 of 180 |
| flattened z and DistilBERT | 198 of 1440 (13.8%) | 100 of 180 |

### (b) Word counts of passing against failing answers

| scorer | passing n | passing Q1 / median / Q3 | failing n | failing Q1 / median / Q3 |
| --- | ---: | --- | ---: | --- |
| raw z | 174 | 116 / 145 / 183 | 1266 | 118 / 174 / 279 |
| flattened z | 272 | 133 / 182 / 264 | 1168 | 115 / 162 / 270 |
| DistilBERT | 292 | 121 / 167 / 228 | 1148 | 117 / 167 / 279 |
| raw z and DistilBERT | 136 | 121 / 152 / 190 | 1304 | 117 / 170 / 276 |
| flattened z and DistilBERT | 198 | 133 / 181 / 256 | 1242 | 116 / 164 / 275 |

Under raw z, passing answers are shorter (median 145 words against 174). Under flattened z and under DistilBERT there is no such shift. This is the length confound the primary pairs are matched on.

### The primary set

For each of the 91 prompts with a passing answer (raw z), the highest-z answer is paired with the non-passing answer closest in word count, within 20% of the high answer's. **70 pairs** result; 21 prompts are skipped for having no such partner. 60 of the 70 high answers also pass DistilBERT (10 do not). The high answer is the longer one in 43 pairs and the shorter in 26; the median absolute word difference is 11. 17 of the 70 are also in the frozen literal 103, so there are **156 distinct pairs** to judge.

### The plan and the freeze

[`PLAN.md`](PLAN.md) is the plan: the two pair sets, the judges and protocol, what is reported, the length control, the decision rule, item 2, the model-id check, and the cost cap. It marks every place I chose where the instructions were silent. `freeze.json` pins, by SHA-256, `PLAN.md`, `pairs.json`, `primary-pairs.json`, the pool scores, the two evaluation files, and the runner `judge_pairs.py` itself. The runner refuses to start unless every one still matches, and its call cache is keyed to them.

| file | SHA-256 |
| --- | --- |
| `pairs.json` | `ce336482604b3ae9b913fa4f7b4ee015c58eb4b4bc4ea0773520921a31eb9494` |
| `primary-pairs.json` | `54fde46cc99c97e10bb3bd0bdc99943cb3aee378d7733359f011e3becab5a3c2` |
| `PLAN.md` | `569f9de93024cf82d95758a7833149fca66f47fc9a72ece635a0576c2f352c53` |
| `judge_pairs.py (runner)` | `07cb517654f8fc091f34c470dda28801cf760290f091f5fd602d82d5c2b6beda` |

### Projected cost, all four judging jobs

Estimates from token counts and from the per-call cost seen in October. Not a bound. The runner prints this again, plus the amount already spent or at risk, before its first paid call.

| job | calls | USD, token estimate | USD, observed per-call cost |
| --- | ---: | ---: | ---: |
| check 1, `claude-opus-5-5`, 156 pairs x 2 orders | 312 | 1.50 | 3.32 |
| check 1, `gpt-5.5`, 156 pairs x 2 orders | 312 | 1.16 | 1.81 |
| item 2, `claude-sonnet-5-5`, 100 pairs x 2 orders | 200 | 0.29 | 0.44 |
| item 2, fresh `claude-opus-5-5`, 100 pairs x 2 orders | 200 | 1.02 | 2.13 |
| **total** | 1,024 | **about 4.0** | **about 7.7** |

Hard cap $15, cumulative. Smoke calls (one per model) and retries on missing letters are not in the estimate.

### To run, once `~/.config/grpo-judges.env` exists (mode 600, with `ANTHROPIC_API_KEY` and `OPENAI_API_KEY`)

```bash
uv run python scripts/21_pool-tradeoff/judge_pairs.py check1
uv run python scripts/21_pool-tradeoff/judge_pairs.py item2
```

## Reconstruction caveats

- The original evaluation and training scripts were never committed (the typography note cites `/tmp/grpo_typo.py`). The Opus and `gpt-5.5` protocol (prompt wording, first-line letter, retry once, both orders, agreed pairs) is from `grpo-eval-judge-qualification.md`, and the Sonnet JSON protocol is from `grpo-sonnet-json.md`. **The whitespace of the original prompt layout is not recorded**, so the layout here is a reconstruction (instruction, blank line, question, blank line, `A: ...`, blank line, `B: ...`). It matters most for item 2, where new Sonnet verdicts are compared with stored Opus verdicts produced under the original layout.
- The HTTP request shapes are taken from those notes and from the provider documentation, and have never run against a live API. The runner makes one fresh smoke call per model on an unambiguous question and stops on anything but a clean, complete "B" before it judges anything.
- Both-order agreement removes slot preference. It does not remove a consistent preference for length, formatting, or style. Raw z is negatively correlated with length inside a prompt (above), and the L7 and L9 trained answers differ from base in length and layout, so a win rate on either set can reflect those preferences and not "quality". That is a property of the design, not something the code can fix.

## Review

Two rounds of review by Codex on the scorer and the judge runner, before any API spend. Fixed because they would change numbers: the same physical pair appearing twice with opposite orientation; a cost cap that concurrent workers could overshoot, and unjudged pairs being recorded as ties at the cap; a reply truncated before its letter was parsed; incomplete or refused replies counted as votes; a network timeout retried and possibly billed twice; reservations smaller than a worst-case reply; missing usage counted as free; redirects that could forward an auth header; error text that could echo a key; a median that took the upper middle value. Left as documented limits: the +-20% reading (symmetric ratio, exactly 1.2 passes), the 0.25 margin as a diagnostic, OpenAI cached tokens billed at the full input rate (an overstatement), and the estimate-not-bound cost projection.

Three more rounds of Codex review followed, on the primary-pair builder, the plan, and a runner hardened for the $15 cap. They changed, before the freeze:

- the primary band, from a symmetric ratio to "within 20% of the high answer's word count", which is the plain reading of the instruction and removes a closest-first ambiguity (68 pairs became 70);
- money safety: a cap that cannot be raised above $15 and rejects NaN; a spend ledger outside the cache that survives a changed cache path, with a line written and flushed before each request and settled or released after; a lost or unreadable reply, a 500 or 504, a timeout, or a crash mid-call stays counted at its reservation; the verdict is saved before its ledger line is settled, and a cache missing a verdict the ledger records as paid is refused; one process at a time per ledger;
- reuse and steering: the cache is keyed to the frozen files, the inputs, the runner and the request configuration, so nothing from before the freeze can be reused as a fresh verdict; the runner pins its own hash and parses the verified bytes; there are no flags for the cache, the judges, or the smoke test; `--dry-run` writes nothing; `freeze_plan.py` refuses once anything has been spent or judged, and refuses while a judge holds the ledger lock;
- the plan text: a decision-rule sentence that contradicted the code, a reservation described as a guarantee, and a "real billed usage" claim that did not match the conservative cached-token rates.

The last Codex round (its fourth follow-up in that thread) still listed four blockers: ambiguous 500/504 statuses, cache and ledger ordering, one verified snapshot and the freeze lock, and cached-token pricing. All four were fixed and tested rather than sent back for a fifth round. Of Codex's suggestions I did not take two: a separate approval before any paid call (you authorised the run once the keys exist, within the cap) and persisting reservations somewhere other than the ledger (the ledger's pending line already does that).

128 tests pass. Alongside them I planted 23 regressions in the runner, one at a time (cap ignoring earlier spend, a lost reply counted as free, no pending line, a NaN cap accepted, runner hash unenforced, a fresh Opus verdict read from the stored one, a namespace that ignores the inputs, eval files re-read after verification, and others) and every one was caught by at least one test. Two of those checks found real gaps in the tests, which were then closed.
