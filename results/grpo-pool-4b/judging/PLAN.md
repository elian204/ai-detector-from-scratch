# Stage B plan: the same check on a larger base model (`Qwen/Qwen3-4B-Base`)

Written and frozen before any judge verdict. `freeze.json` pins, by SHA-256, this file, `primary-pairs.json`, `pairs.json`, `splits.json`, the 4B pool and its scores, the 0.6B primary pairs and stored verdicts that the report reads, the runner, and the wrapper. Before hashing, the freeze script rebuilds every pair list and split from the scored pool and refuses if any file differs. No training. **Hard cap $5** (see *Cost* for how it is enforced), on a spend ledger of its own: the 0.6B run's $7.21 is not shared with it. The judges are called with the same credentials as in the 0.6B run, read from the key file `~/.config/grpo-judges.env` (the runner does not read exported variables).

Everything not stated here is exactly as in the 0.6B plan (`results/grpo-pool-tradeoff/PLAN.md`, with its addendum): the judges, the protocol, the reading of the letters, the cost accounting, the model-id check, the decision rule. The choices I made where the instructions were silent are marked **[analyst choice]**.

## Same runner, new wrapper

The runner is `scripts/21_pool-tradeoff/judge_pairs.py`, **byte-identical** to the runner of the 0.6B freeze (the wrapper refuses to start otherwise, and the freeze refuses to be written otherwise). It is not edited. `scripts/22_larger-base/stage_b_judge.py` is new code and is pinned in the freeze: it imports the runner as a library and sets only the runner's own path and cap constants (the stage-B folder, its freeze and pinned files, a separate cache and ledger, and a $4.50 spending limit under the $5 hard cap). Before the runner is imported (importing runs its top-level code) it refuses unless it is the frozen wrapper, the runner is the 0.6B runner, and the freeze pins exactly the expected input files; it also rejects a worker count outside 1 to 4 or a non-finite or non-positive spending limit, and it executes the runner from the very bytes it hashed. It runs check 1 only (there is no item 2). A dry run prints the pair counts, the effective cap and the projected cost and writes no file; a live run prints the same before its first paid call.

## Pair sets

**Primary** (`primary-pairs.json`): the pairs the frozen 0.6B rule gives on the 4B pool, built by the unchanged `stage1_prepare.primary_pair`. For each prompt whose highest-z answer passes (raw z > 0), the high answer is paired with the non-passing (z <= 0), non-empty answer closest in word count, within 20% of the high answer's word count (|diff| <= 0.2 x words(high)); when two non-passing answers are equally close, the lower pool index is the partner; when two answers tie for the highest z, the higher pool index is the high answer (the order `stage1_prepare` uses; of the 180 prompts, only `validation-00078` has a tied passing maximum (z = 4.25, answers 2 and 5, resolved to answer 5), and it is one of the 59 pairs); the prompt is skipped if there is no partner. **59 pairs**, equal to the stage-A candidate file once its `NOT_FROZEN` marker is removed.

**Fallback** (`pairs.json`): for each prompt that has a passing answer but no primary pair (41 prompts), take its **highest-z passing answer that has a partner**, with the same partner rule, anchored on that answer. **22 pairs.** By construction the answer the primary rule took as the prompt's top answer (highest z, ties to the higher pool index) had no partner, so **a fallback high answer is never that answer**, which makes it a different kind of "high" from the primary set's. **[analyst choice: among passing answers with equal z, the higher pool index is tried first, as for the primary set's top answer.]** A prompt with no such answer stays out. The runner reports the fallback pairs in its `secondary_z` row; here that row means "fallback", and its `secondary_distilbert` and `secondary_z_flat` rows are empty and mean nothing.

Empty answers (68 in the pool) are never eligible as either side, as in stage A.

## Judges, protocol, reporting

`claude-opus-5-5` and `gpt-5.5`, both orders, agreeing verdicts only, with the 0.6B protocol and prompt layout. For every set and split, per judge: high-side wins, losses and ties; the win rate among decided pairs with a Wilson 95% interval; the same numbers split by whether the high answer is the longer or the shorter; the mean word difference; each under the documented reading of the letters, with the strict reading as a sensitivity row. Percentages are computed from the counts.

## Decision rule: the 59 primary pairs only

Unchanged. Applied to each judge separately on its win rate among decided pairs: **>= 45%**, no meaningful quality penalty for passing answers; **<= 35% with the Wilson 95% upper bound below 50%**, a penalty; otherwise inconclusive. At every positive number of decided pairs; zero decided is inconclusive; the decided count accompanies the label. The combined label is the shared label if both judges agree, and "inconclusive (judges differ)" otherwise. The fallback set, the pooled line, the splits, and the comparison with the 0.6B never feed the rule and trigger nothing.

## Second line: primary and fallback pooled (81 pairs)

Reported with the same numbers per judge, descriptive only. It mixes two kinds of "high" answer (the prompt's top-z answer, and a lower-ranked passing answer), so it is a second line and not a larger test of the same thing.

## Descriptive splits of the primary set (`splits.json`, membership fixed here)

Single-block means the answer's stripped text contains no newline character; multi-line means it does. **[The definition is fixed by your counts: testing for a blank line instead gives 35 and 24.]**

| split | pairs |
| --- | ---: |
| same layout (both single-block 21, both multi-line 15) | 36 |
| different layout | 23 |
| &nbsp;&nbsp;of which high single-block against low multi-line | 22 |
| &nbsp;&nbsp;of which high multi-line against low single-block | 1 |
| no markdown bold on either side (no `**`) | 43 |
| clean contrast (high passes raw z, flattened z and DistilBERT; low fails all three) | 39 |
| high passes DistilBERT | 46 |
| high fails DistilBERT | 13 |
| high longer / high shorter / equal length | 34 / 22 / 3 |

The no-bold and clean-contrast definitions are the 0.6B addendum's, unchanged.

## The 0.6B side, post hoc

For the side-by-side table, the 0.6B primary verdicts are read from the stored `check1-verdicts.json` through the same split definitions, with no new call. The same-layout and different-layout splits are **post hoc for the 0.6B** (57 of its 70 pairs are same-layout): the layout definition was written after its verdicts had been seen. The other 0.6B rows were declared before its verdicts: high passes DistilBERT and the length split in the 0.6B plan, no-bold and clean contrast in its addendum. The comparison is descriptive; there is no test across the two models.

## The 4B pool, and what it makes harder to read

- The 4B answers are much closer to the requested length, and 68 of the 1,440 are empty and left unscored.
- In this pool the top answer of a prompt often has no partner within 20% of its length: 41 of the 100 prompts that have a passing answer. The primary set drops those prompts. That does not make its high answers typical in length: 17 of the 59 high answers are still more than 20% away from their prompt's median word count (the largest, 319 words against a median of 187), so the length control matters here too.
- Layout is a candidate confound: 22 of the 59 primary pairs put a single-block high answer against a multi-line low answer. The same-layout split exists to look at that.
- Both-order agreement keeps only verdicts that do not depend on the slot, but a position preference can still turn a pair into a tie and so change the decided denominator; and it does not remove a consistent preference for style, length or layout in either judge. The prompt layout and request shapes are reconstructions, as before.

## Cost

The runner prints two projections before any paid call: one from a word-based token estimate at list prices, one from the per-call costs recorded in the October (L5) run on 200-word pairs. Neither includes the two smoke calls or retries. The cap is enforced on **reservations**: each call reserves a worst-case cost before it is made (about $0.04 for an Opus call and $0.05 to $0.07 for a GPT call on these pairs), and the runner stops if the ledger total plus a reservation would pass its limit. A settled charge can differ from its reservation (the token estimate has a fixed overhead, and some failed requests are assumed unbilled), and the runner does not bound that difference. So the runner is given **$4.50** rather than $5, a margin of $0.50, about seven of the largest reservations, with at most four workers and so at most four reservations in flight. This is a margin, not a proof: the guarantee is "the ledger is capped at $4.50 on reservations, with a $0.50 buffer under the $5 hard cap", and the projected spend is far below it. A stop keeps the finished calls and never records an unjudged pair as a tie. If the cap stops the run, nothing is reported as a result, and I say so and wait.

The report script re-hashes every frozen file, pool input and historical 0.6B input against the freeze, checks that the runner it imports is the frozen one and that the verdict file records that freeze, and stops on a missing, duplicate or invalid verdict, before it tallies anything. The stored 0.6B verdict file also holds the old secondary pairs; for it the report requires full coverage of the 70 primary pairs and ignores the rest.

## Not part of this plan

Item 2 (Sonnet against Opus) is not repeated. Your blind-reading labels are scored separately, against the key, only after you send them.
