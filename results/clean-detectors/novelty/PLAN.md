# Novelty test plan: is N1 human-like, or only new to the detectors?

Written on 1 January 2027. Committed with its code, before any of the new text was generated and before either copy was trained. No API calls. Our own GPUs only. The original clean detectors are not changed or replaced, and no weights are released.

**The question.** N1 (the letters-page prompt) passes the detectors far more often than the current prompt, but the detectors never saw N1 in training. So we teach N1 to copies of two detectors and look at what else they then catch.

## The copies

- One copy each of clean Qwen3 and clean DistilBERT, trained from the same starting models with the same recipe and seed as the originals (`06_train.py`).
- **Training data:** every row of the original files, unchanged, plus N1 text in the AI class: 1,500 answers each from the 0.6B and 4B base models for training, and 150 each for validation, all at temperature 1.0 / top-p 0.95. Short, empty and repeated texts drop out in the usual cleaning.
- **Questions:** from the source documents of the original training and validation splits. None is one of the 400 step 2 questions, and none shares a source document with the reserved ones.
- **Same number of human texts.** Each N1 text is paired with one more human window of the same source, the unused one closest in length (never more than 10% apart), drawn from the human texts already in that split. Both get the same cuts at the same ends, as in step 1.
- **No overlap with the tests.** An added window is refused if it shares 30 words in a row with a human or step 2 test text, or repeats a text already in the training file. Any test answer, N3 included, that shares 30 words in a row with a training text of the copies is left out of the results and counted.
- A new letter or question after a complete sentence ends an N1 answer before it is used for training. N1 windows that still contain the prompt's own phrases ("A reader asks", "Our correspondent replies", "letters page") are refused, so the copies cannot learn those.

## The test texts

All generated at temperature 1.0 by the 0.6B, 4B and 8B base models, for the 400 step 2 questions, two answers each, shaped by the step 2 length rule (150-300 words):

| Text | Seen by the copies in training? |
|---|---|
| N1, unseen questions (step 2 answers) | the framing yes, the questions no |
| N2, course handout (step 2 answers) | no |
| **N3, brand new** | no |
| current prompt and S (step 2 answers) | yes, already by the originals |

The exact N3 prompt, chosen without any trial against a detector (`\n` is a line break): `Public evening talk at the town library, programme notes\n\nTonight's question: {question}\n\n`

**Human text, 150-300 words, held out:** the 1,209 step 1 windows from all sources, and the step 2 references (1,575 reserved passages and 1,400 ELI5 answers).

## What is reported

Originals against copies on the same texts: the pass rate (P(AI) < 0.5) for Qwen3, for DistilBERT and for both together, out of kept answers and out of all answers, by model size and question set, with 95% intervals over questions, and for the main numbers the share of the old rate that is kept, with a paired interval. The same for human text, over source documents, with every document counted once in each set. Also the accuracy of both versions on the original test split.

## How it is read, fixed now

The main numbers are the share of kept answers that pass **both** detectors, over all three model sizes and both question sets together, and the same share of human texts (the average of the three human sets).

1. **Did the copies learn N1?** If the N1 rate on unseen questions does not fall to half or less, the test says nothing.
2. **Does human text still pass?** It does if the average rate falls by 5 points or less and no single set falls by more than 10.
3. If 1 and 2 hold:
   - **Mostly novelty:** N2 and N3 both fall to half of their old rate or less.
   - **Holds up against N1 training:** N2 and N3 both keep at least 80% of their old rate. This supports "hard to tell from human writing" for these two detectors, but is not the same as passing as often as human text. The human rate is shown next to it.
   - **Mixed:** anything else, with the numbers.
4. If the originals pass N2 or N3 at less than 10%, there is too little room to see a fall. Then the result is inconclusive, and the numbers are only described.

**Extra check.** The copies may simply be stricter with everything. So each copy's threshold is also moved until its own human rate equals the original's, and the same comparison is made again. This uses the test humans to set the threshold, so it is a check and not the main result.

**Limits known now.** One training run per detector, so some of any change is chance. The added text is also extra base-model text at temperature 1.0, so a fall on N2 and N3 would show that the detectors lacked this kind of text, not that the letters-page wording itself was the reason.

## Change, 1 January 2027, before any score of either copy was read

The first training run of the Qwen3 copy failed in epoch 1. This GPU trains in half precision (float16), which holds numbers up to 65,504. The output of the last layer's feed-forward block reached about 111,000, the loss became "not a number", and the run was useless. It was thrown away and is not reported as a copy.

The copy is trained again from the start with the same data, seed and settings. The only change is that the **last layer runs in full precision** (float32). With the failed run's weights, on 545 of the 3,266 validation texts, this gives no overflow and the same label as full precision throughout on every text (largest difference in a raw output 0.0036). The run now also stops at the first logged loss that is not a number. No such loss appeared in the original Qwen3 run, which is not retrained. Two trainings can still differ by chance, as noted above. The DistilBERT copy trained normally.

If this run fails too, the Qwen3 half of the test is reported as failed, not repeated with other seeds.

## The Qwen3 copy failed a second time, still before any score of either copy was read

With the last layer in full precision the loss still became "not a number", near the end of epoch 1. No checkpoint was saved, so the place where it broke is not known. As fixed above, the Qwen3 half is reported as failed and is not run again under this plan.

The main numbers need both detectors, so **the test has no reading under its own rule**. What remains is DistilBERT alone: the same tables, and the same limits applied to it as a description, not as the planned result.
