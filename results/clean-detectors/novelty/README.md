# Novelty test: is N1 human-like, or only new to the detectors?

1 January 2027. Rules fixed before any score of a copy was read: [PLAN.md](PLAN.md). All tables: [TABLES.md](TABLES.md). Training data counts: [dataset.json](dataset.json). No API calls, no weights released, the original detectors are unchanged.

## Result

**The test gives no answer. The Qwen3 copy could not be trained, and the DistilBERT copy learned to reject N1 together with much human writing.**

Our rule was: if N2 and the new prompt N3 drop sharply *while human text still passes*, the gain of N1 was mostly novelty. They dropped sharply, but human text did not keep passing. So this is not evidence for novelty, and not evidence against it.

DistilBERT alone, same texts for both versions, share that passes (P(AI) below 0.5):

| Text, 150-300 words | Original | Copy trained with N1 | Copy, threshold moved to the original's human rate |
|---|---:|---:|---:|
| **Human, average of three sets** | **87.2%** | **53.7%** | 87.2% |
| - step 1 windows, all sources (878 documents) | 90.4% | 62.3% | 94.0% |
| - reserved passages (146 documents) | 97.4% | 83.6% | 97.2% |
| - ELI5 answers (1,400) | 73.7% | 15.1% | 70.4% |
| **N1, unseen questions** | 54.7% | 5.0% | 39.3% |
| **N2, course handout** | 41.3% | 4.3% | 34.1% |
| **N3, library talk, brand new** | 45.3% | 4.5% | 37.5% |

Model text: answers kept by the length rule, 0.6B, 4B and 8B together, temperature 1.0.

- **At the normal threshold** the copy catches 95% of N1, N2 and N3, but it also calls 85% of human ELI5 answers AI. The plan allowed the human average to fall by 5 points. It fell by 33.5 (95% interval 31.6-35.4).
- **At the original's average human rate** the copy's pass rate is 72% of the original's for N1 (68-76), 83% for N2 (78-87) and 83% for N3 (79-87). N1 had to fall to half or less before N2 and N3 may be read, so this check gives no answer either.
- **The largest losses are on unfamiliar human text.** Among the step 1 windows, counting each document once, the ten sources that are in the training data fall from 99% to 90% together. Three web sources that are not in it fall from 88% to 55%: CNN/Daily Mail 90% to 65%, FineWeb 86% to 50%, FineWeb-Edu 88% to 43%.
- It is a worse detector on its own test split too: 92.3% of human texts right, against 97.4% for the original.

A likely reason, not tested: N1 answers read like informal letters, and the human texts added next to them came from the original sources, which are mostly formal. The copy may have learned "informal means AI".

## The Qwen3 copy

It failed twice, both times in epoch 1, because the loss became "not a number".

1. The GPU trains in half precision, which holds numbers up to 65,504. One block of the last layer reached about 111,000.
2. It was trained again with the last layer in full precision, and failed near the end of epoch 1. No checkpoint was saved, so the second cause is not known.

It was not tried again, as written in the plan before the second run. **A working Qwen3 copy would not change the main result.** That result counts texts that pass both detectors, and the DistilBERT copy alone already holds the human average at 53.7% or less. The two originals together pass 86.4%.

## Limits

- One training run of one small detector. Some of any change is chance.
- The equal-rate check uses the test humans to set the threshold.
- The analysis by source was made after seeing the scores. The single sources above have 2 to 317 documents each.
- Applying the plan's limits to DistilBERT alone is a description, not the planned test.

## What a better test needs

Informal human writing, for example forum answers, added next to N1 in training, and kept apart from the ELI5 answers used for testing. Otherwise a copy can reach a low N1 rate by rejecting informal writing in general. For Qwen3, full precision throughout is the next thing to try. Whether it prevents the second failure is not known.
