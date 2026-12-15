# Pool trade-off check

No training. Two checks were asked for. The scoring half of check 1 is done. **No judge has been called**, because this environment has no Anthropic or OpenAI key (no key variable, no env file; the earlier keys were read from a local file that was deleted after use). Nothing in the judged tables below exists yet, and none of it is guessed.

1. Is the quality/detector trade-off already present in base samples? For each prompt, the highest-z and lowest-z answers of the 8 base-pool answers, within ±20% in word count, judged by `claude-opus-5-5` and `gpt-5.5`, both orders, agreeing verdicts only.
2. Score the L9 step-20 and L7 step-40 evaluation pairs with the Sonnet JSON reward judge, both orders, and report Sonnet against Opus pair by pair.

## What is in this folder

| file | what |
| --- | --- |
| `pool-scores.json` | z, whitespace-flattened z, DistilBERT P(human), word count for all 1,440 pool answers |
| `pairs.json` | the 103 frozen canonical pairs, with answer texts |
| `summary.json` | validation, pair counts, length statistics, sigmoid(z) > 0.5 counts, pair digest |
| code | `scripts/21_pool-tradeoff/score_pools.py`, `judge_pairs.py`; tests in `tests/test_pool_tradeoff.py` (35 pass) |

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

## Cost, and what needs your OK

Projected from token counts and from the per-call cost seen on 200-word pairs in the L5 run. These are estimates, not an upper bound (retries and the smoke test are not in them). A hard `--max-usd` cap, default $15, aborts the run instead of recording unjudged pairs as ties.

| piece | calls | USD, token estimate | USD, observed per-call cost |
| --- | ---: | ---: | ---: |
| check 1, `claude-opus-5-5`, 103 pairs x 2 orders | 206 | 1.03 | 2.19 |
| check 1, `gpt-5.5`, 103 pairs x 2 orders | 206 | 0.82 | 1.20 |
| item 2, `claude-sonnet-5-5`, 100 pairs x 2 orders | 200 | 0.29 | 0.44 |
| **total** | 612 | **about 2.1** | **about 3.8** |

Spent so far: **$0**. Local scoring used a shared GPU for a few minutes.

Two things need a decision before any money is spent:

1. **Keys.** Put `ANTHROPIC_API_KEY` and `OPENAI_API_KEY` in `~/.config/grpo-judges.env` (mode 600, outside the repository). The script does not accept them on the command line and never prints or caches them. The `ask-claude` and `ask-codex` tools run different models and settings than the qualified judges, so they are not a substitute.
2. **Literal pairs or an in-band search.** The rule as written gives n = 36 for z. If "skip the prompt if no such pair" was meant to allow a fallback, every prompt has some in-band pair, and taking the widest-gap in-band pair per prompt gives 180 prompts per selection and 314 unique pairs (101 of them already among the 103). Its mean z gap is 5.15 against 6.72 for the extremes, so the contrast is smaller but not much. It would cost roughly 3x check 1, about $4 to $7 more for the two judges. Not frozen, not judged; the 103 are what is frozen.

## Reconstruction caveats

- The original evaluation and training scripts were never committed (the typography note cites `/tmp/grpo_typo.py`). The Opus and `gpt-5.5` protocol (prompt wording, first-line letter, retry once, both orders, agreed pairs) is from `grpo-eval-judge-qualification.md`, and the Sonnet JSON protocol is from `grpo-sonnet-json.md`. **The whitespace of the original prompt layout is not recorded**, so the layout here is a reconstruction (instruction, blank line, question, blank line, `A: ...`, blank line, `B: ...`). It matters most for item 2, where new Sonnet verdicts are compared with stored Opus verdicts produced under the original layout.
- The HTTP request shapes are taken from those notes and from the provider documentation, and have never run against a live API. The runner makes one fresh smoke call per model on an unambiguous question and stops on anything but a clean, complete "B" before it judges anything.
- Both-order agreement removes slot preference. It does not remove a consistent preference for length, formatting, or style. Raw z is negatively correlated with length inside a prompt (above), and the L7 and L9 trained answers differ from base in length and layout, so a win rate on either set can reflect those preferences and not "quality". That is a property of the design, not something the code can fix.

## Review

Two rounds of review by Codex on the scorer and the judge runner, before any API spend. Fixed because they would change numbers: the same physical pair appearing twice with opposite orientation; a cost cap that concurrent workers could overshoot, and unjudged pairs being recorded as ties at the cap; a reply truncated before its letter was parsed; incomplete or refused replies counted as votes; a network timeout retried and possibly billed twice; reservations smaller than a worst-case reply; missing usage counted as free; redirects that could forward an auth header; error text that could echo a key; a median that took the upper middle value. Left as documented limits: the +-20% reading (symmetric ratio, exactly 1.2 passes), the 0.25 margin as a diagnostic, OpenAI cached tokens billed at the full input rate (an overstatement), and the estimate-not-bound cost projection.
