# Stage B: the pool trade-off check on `Qwen3-4B-Base`

Does an answer that the detector rates "human" (sigmoid(z) > 0.5) lose to a comparable-length answer that it rates "AI", in a **frozen base model's own samples**, with no training? Stage A built the 4B pool and the pairs ([../README.md](../README.md)). This is the judging, run exactly as the 0.6B check ([../../grpo-pool-tradeoff/README.md](../../grpo-pool-tradeoff/README.md)).

The plan, pairs, splits, wrapper, runner and inputs were frozen and pushed in commit `e74da34` **before the first verdict** ([PLAN.md](PLAN.md), [freeze.json](freeze.json)). The runner is byte-identical to the 0.6B runner (SHA-256 `07cb5176...`); the wrapper is new, pinned, and tested. Judges: `claude-opus-5-5` and `gpt-5.5`, both orders, agreeing verdicts only.

## Decision rule (59 primary pairs): a penalty, for both judges

| judge | high-side wins / losses / ties | win rate among decided pairs | Wilson 95% | label |
| --- | --- | ---: | --- | --- |
| `claude-opus-5-5` | 11 / 43 / 5 | 20.4% (11 of 54) | [11.8%, 32.9%] | penalty |
| `gpt-5.5` | 9 / 42 / 8 | 17.6% (9 of 51) | [9.6%, 30.3%] | penalty |

Combined: **penalty** (both judges give the same label). The report's labels, computed from the exact counts, equal the labels the runner printed.

## Side by side, 0.6B and 4B

Cells are high-side wins / losses / ties, then the win rate among decided pairs with an exact Wilson 95% interval, documented reading of the letters. The 0.6B column is the stored verdicts; its same-layout and different-layout rows are **post hoc** (the layout definition was written after its verdicts were seen). Everything marked 4B was declared before any verdict.

| set | 0.6B Opus | 0.6B GPT | 4B Opus | 4B GPT |
| --- | --- | --- | --- | --- |
| **primary (decision rule)** | 70: 20/43/7, 31.7% [21.6, 44.0] | 70: 21/42/7, 33.3% [22.9, 45.6] | 59: 11/43/5, 20.4% [11.8, 32.9] | 59: 9/42/8, 17.6% [9.6, 30.3] |
| high answer longer | 43: 12/26/5, 31.6% [19.1, 47.5] | 43: 14/25/4, 35.9% [22.7, 51.6] | 34: 7/26/1, 21.2% [10.7, 37.8] | 34: 5/24/5, 17.2% [7.6, 34.5] |
| high answer shorter | 26: 7/17/2, 29.2% [14.9, 49.2] | 26: 6/17/3, 26.1% [12.5, 46.5] | 22: 3/15/4, 16.7% [5.8, 39.2] | 22: 3/16/3, 15.8% [5.5, 37.6] |
| same layout (0.6B post hoc) | 57: 17/35/5, 32.7% [21.5, 46.2] | 57: 18/33/6, 35.3% [23.6, 49.0] | 36: 8/25/3, 24.2% [12.8, 41.0] | 36: 7/24/5, 22.6% [11.4, 39.8] |
| of which both single-block | 44: 14/27/3, 34.1% [21.6, 49.5] | 44: 13/27/4, 32.5% [20.1, 48.0] | 21: 5/14/2, 26.3% [11.8, 48.8] | 21: 5/13/3, 27.8% [12.5, 50.9] |
| of which both multi-line | 13: 3/8/2, 27.3% [9.7, 56.6] | 13: 5/6/2, 45.5% [21.3, 72.0] | 15: 3/11/1, 21.4% [7.6, 47.6] | 15: 2/11/2, 15.4% [4.3, 42.2] |
| different layout (0.6B post hoc) | 13: 3/8/2, 27.3% [9.7, 56.6] | 13: 3/9/1, 25.0% [8.9, 53.2] | 23: 3/18/2, 14.3% [5.0, 34.6] | 23: 2/18/3, 10.0% [2.8, 30.1] |
| of which high single-block vs low multi-line | 9: 2/6/1, 25.0% [7.1, 59.1] | 9: 2/6/1, 25.0% [7.1, 59.1] | 22: 3/17/2, 15.0% [5.2, 36.0] | 22: 2/17/3, 10.5% [2.9, 31.4] |
| of which high multi-line vs low single-block | 4: 1/2/1 | 4: 1/3/0 | 1: 0/1/0 | 1: 0/1/0 |
| no markdown bold | 56: 17/34/5, 33.3% [22.0, 47.0] | 56: 16/34/6, 32.0% [20.8, 45.8] | 43: 10/28/5, 26.3% [15.0, 42.0] | 43: 8/28/7, 22.2% [11.7, 38.1] |
| clean contrast | 47: 15/29/3, 34.1% [21.9, 48.9] | 47: 15/28/4, 34.9% [22.4, 49.8] | 39: 5/31/3, 13.9% [6.1, 28.7] | 39: 4/32/3, 11.1% [4.4, 25.3] |
| high passes DistilBERT | 60: 18/35/7, 34.0% [22.7, 47.4] | 60: 19/35/6, 35.2% [23.8, 48.5] | 46: 7/36/3, 16.3% [8.1, 30.0] | 46: 5/36/5, 12.2% [5.3, 25.5] |
| **fallback set (4B only)** | n/a | n/a | 22: 5/13/4, 27.8% [12.5, 50.9] | 22: 5/16/1, 23.8% [10.6, 45.1] |
| **primary + fallback pooled (4B only)** | n/a | n/a | 81: 16/56/9, 22.2% [14.2, 33.1] | 81: 14/58/9, 19.4% [12.0, 30.0] |

The 0.6B counts are the ones reported when it was run (primary 20/43/7 and 21/42/7); your 57 of 70 same-layout count is confirmed.

## What this shows, and what it does not

- **The penalty is present in the 4B base samples, for both judges, with no training.** The decision rule gives "penalty" on 59 pairs, and the point estimates (20.4%, 17.6%) are below the 0.6B ones (31.7%, 33.3%). The intervals overlap in every row, and no cross-model test was declared, so "stronger at 4B" is a pattern in point estimates, not a finding.
- **It is not a length effect.** The high answer loses whether it is the longer answer (21.2%, 17.2%) or the shorter one (16.7%, 15.8%); the mean word difference is 3.0 words.
- **Layout does not explain it.** Within same-layout pairs the high answer still wins only 24.2% (Opus) and 22.6% (GPT), with Wilson upper bounds of 41.0% and 39.8%. Layout does matter at the margin: the 22 pairs where a single-block high answer meets a multi-line low answer go 15.0% and 10.5%, and 22 of the 23 different-layout pairs are of that kind (the other one is a multi-line high answer against a single-block low answer). At 0.6B the same-layout rate (32.7%, 35.3%) was close to the overall one.
- **Where all three detectors agree, the high answer does worst:** clean contrast, 5 wins to 31 losses (Opus) and 4 to 32 (GPT). Bold is not the cause: with no bold on either side, 26.3% and 22.2%.
- **The fallback pairs point the same way but are less certain:** 27.8% [12.5, 50.9] and 23.8% [10.6, 45.1] on 22 pairs, and the Opus interval includes 50%. These high answers are not the prompt's top-z answer (by construction), so they are a different kind of "high". Pooled, 81 pairs: 22.2% and 19.4%. Nothing here feeds the decision rule.
- **Not shown:** that the judges are right (the blind reading exists to check that), that the quality loss is caused by the detector score and not by a feature that goes with it, or what happens under training. The judges are two models sharing the same prompt layout, and both-order agreement does not remove a shared preference for style.

## Sensitivity, cost, audit

- **Strict reading of the letters** (replies with prose after the letter not counted): 4B primary 9/42/8 (17.6%) for both judges; fallback 5/12/5 (29.4%) for Opus and 5/16/1 (23.8%) for GPT; pooled 14/54/13 (20.6%) and 14/58/9 (19.4%). The label does not change.
- **Cost: $2.30**, including the two smoke calls, against projections of $1.38 (token estimate) and $2.66 (per-call cost seen in October), under the $4.50 enforced cap (hard cap $5) on a ledger of its own: 163 paid calls per judge.
- **Model ids:** Opus returned `claude-opus-5-5` and GPT `gpt-5.5-2026-04-23`, the October ids; none differ.
- **Audit:** 9 of 81 pairs had orders that disagreed for each judge; 5 Opus replies carried prose after the letter and none for GPT; no incomplete replies.

## Files

[PLAN.md](PLAN.md) and [freeze.json](freeze.json) (frozen before any verdict); [primary-pairs.json](primary-pairs.json) (59), [pairs.json](pairs.json) (the 22 fallback pairs; the runner's `secondary_z` row means "fallback" here), [splits.json](splits.json); [check1-verdicts.json](check1-verdicts.json) (every verdict, the runner's output); [stage-b-report.json](stage-b-report.json) (every tally, with unrounded rates and Wilson bounds, and the strict reading); [run.log](run.log). Code: `scripts/22_larger-base/{prepare_stage_b,freeze_stage_b,stage_b_judge,stage_b_report}.py`, tests in `tests/test_stage_b.py`.

```
python3 scripts/22_larger-base/prepare_stage_b.py      # before the freeze only
python3 scripts/22_larger-base/freeze_stage_b.py       # once, then commit
python3 scripts/22_larger-base/stage_b_judge.py --dry-run
python3 scripts/22_larger-base/stage_b_judge.py        # paid; run it in tmux
python3 scripts/22_larger-base/stage_b_report.py       # re-verifies the freeze, then tallies
```

The blind reading sheet from stage A is not part of this; it is scored separately, against its key, only after the labels arrive.
