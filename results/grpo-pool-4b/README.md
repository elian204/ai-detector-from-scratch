# Larger base model, stage A: `Qwen/Qwen3-4B-Base`

Sampled and scored. **Nothing has been judged and nothing is frozen.** Stage B waits for your OK.

## The model and the sampling

`Qwen/Qwen3-4B-Base` exists on the Hub (ungated, 8.04 GB of bf16 safetensors) and fits on one card: the run peaked at 8.7 GiB per GPU. It was sampled on the same 180 prompts, 8 answers each, with the same prompt text ("Write a standalone answer to the question below in approximately 200 words. Return only the answer.") and the same settings as the existing 0.6B pools: bf16, temperature 0.8, top-p 0.9, 700 new tokens, 8 samples in one batch, text decoded without special tokens and stripped.

The sampler calls the stage-18 trainer's own `render_prompt` and `sample_responses_batched` unchanged. To check that it matches how the original pools were built, it was first run on the **original 0.6B model in the original sequential-seed mode** and compared with the stored pool: **24 of 24 answers were identical** (first three prompts), and again after its resume logic was last changed. The 4B run uses per-prompt seeds (a hash of the seed and the prompt id), so it can resume and does not depend on prompt order, and two GPUs shared the prompts. The random stream cannot match the original for a different model, so this is the same distribution, not the same draws. It took about 80 minutes on two cards.

The scorer is the one used for the 0.6B pool. Before scoring it was re-validated against the values the L runs stored, with errors identical to the original check (max |z| error 0.117, mean 0.013, DistilBERT 1.2e-6).

## Pool shape

| | 4B | 0.6B |
| --- | ---: | ---: |
| answers | 1440 | 1440 |
| empty answers (0 words) | 68 (4.7%) | 0 |
| answers that used all 700 new tokens | 13 | 9 |
| words Q1 / median / Q3 (non-empty) | 157 / 181 / 213 | 117 / 167 / 269 |
| mean words | 192.3 | 198.8 |
| within 160 to 240 words (20% of the 200 asked for) | 57.7% | 21.7% |

The 4B answers sit much closer to the requested length. It also produces **empty answers**, which the 0.6B did not: 68 of 1440. The frozen rule never met an empty answer, so they are reported, left unscored, and not eligible as either side of a pair. A placeholder score could make an empty string a prompt's "highest" answer and hide real passing ones.

## Pass rates

Passing means sigmoid(z) > 0.5 (z > 0), flattened z > 0, DistilBERT P(human) > 0.5, and joint means both detectors pass. The 4B column gives the share of the 1372 scored (non-empty) answers and the share of all 1440 generated answers. The two differ only because of the empties; the 0.6B has none.

| scorer | 4B passing, of scored | 4B, of all generated | 4B prompts with at least one | 0.6B passing | 0.6B prompts with at least one |
| --- | --- | ---: | ---: | --- | ---: |
| raw z | 188 of 1372 (13.7%) | 13.1% | 100 | 174 of 1440 (12.1%) | 91 |
| flattened z | 303 of 1372 (22.1%) | 21.0% | 126 | 272 of 1440 (18.9%) | 113 |
| DistilBERT | 311 of 1372 (22.7%) | 21.6% | 126 | 292 of 1440 (20.3%) | 129 |
| raw z and DistilBERT | 155 of 1372 (11.3%) | 10.8% | 84 | 136 of 1440 (9.4%) | 84 |
| flattened z and DistilBERT | 236 of 1372 (17.2%) | 16.4% | 110 | 198 of 1440 (13.8%) | 100 |

## Word counts, passing against failing (n: Q1 / median / Q3)

| scorer | 4B passing | 4B failing | 0.6B passing | 0.6B failing |
| --- | --- | --- | --- | --- |
| raw z | 188: 141 / 172 / 233 | 1184: 158 / 181 / 211 | 174: 116 / 145 / 183 | 1266: 118 / 174 / 279 |
| flattened z | 303: 154 / 198 / 241 | 1069: 157 / 179 / 207 | 272: 133 / 182 / 264 | 1168: 115 / 162 / 270 |
| DistilBERT | 311: 152 / 187 / 232 | 1061: 158 / 180 / 209 | 292: 121 / 167 / 228 | 1148: 117 / 167 / 279 |
| raw z and DistilBERT | 155: 140 / 180 / 241 | 1217: 158 / 181 / 211 | 136: 121 / 152 / 190 | 1304: 117 / 170 / 276 |
| flattened z and DistilBERT | 236: 154 / 200 / 242 | 1136: 157 / 179 / 208 | 198: 133 / 181 / 256 | 1242: 116 / 164 / 275 |

Under raw z the passing answers are still shorter, but the gap is much smaller than for the 0.6B (172 against 181 words, where the 0.6B had 145 against 174).

## The frozen primary rule on this pool

The same rule, through the unchanged `stage1_prepare.primary_pair`: for each prompt whose highest-z answer passes, pair it with the non-passing answer closest in word count, within 20% of the high answer's, skipping the prompt if there is none.

| | 4B | 0.6B |
| --- | ---: | ---: |
| prompts with a passing answer | 100 | 91 |
| **primary pairs** | **59** | **70** |
| skipped, no partner within 20% | 41 | 21 |
| high answer also passes DistilBERT | 46 | 60 |
| high answer longer / shorter | 34 / 22 | 43 / 26 |
| median absolute word difference | 10 | 11 |

**Why 41 of the 100 prompts get no pair.** The prompts without a partner are the ones where the highest-z answer is a length outlier: its median is 258 words, about 1.49 times its own prompt's median, against 172 words (0.98) for the prompts that do get a pair. Since the 4B's other answers cluster near 180 words, nothing is within 20% of an outlier. In this pool 70.0% of the highest-z answers fall outside 160 to 240 words, against 42.3% of all non-empty answers. So in the 4B pool a high z often goes with an unusual length, and the frozen rule keeps only the prompts where it does not.

For reference, the literal highest-against-lowest rule with the 1.2 length band gives 61 pairs under raw z, 54 under DistilBERT and 70 under flattened z (the 0.6B gave 36, 41 and 51), because the tighter lengths leave more extremes inside the band.

## Files

| file | what |
| --- | --- |
| `pool.jsonl` | the merged pool: 180 prompts x 8 answers, with the generation settings, seeds and the model id on every row |
| `pool-scores.jsonl` | the same rows with raw z, flattened z and DistilBERT P(human); empty answers carry no scores |
| `stage-a-summary.json` | every number above |
| `candidate-primary-pairs.json` | the 59 pairs the rule gives. **Not frozen**: stage B freezes them, with a plan, after your OK |
| `scorer-validation.json` | the scorer check against the stored values |
| `sample-shard0.log`, `sample-shard1.log`, `score.log` | run logs |

Code: `scripts/22_larger-base/` (`sample_pool.py`, `analyze_large_pool.py`), tests in `tests/test_larger_base.py`.
