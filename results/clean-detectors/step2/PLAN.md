# Step 2 plan: prompt and size test

Written on 31 December 2026. Committed with its questions and code, and no results, before any step 2 text was generated. No training, no paid calls, our own GPUs and detectors only. It replaces the draft in `../STEP2-PROMPTS.md`.

**Question:** how often does ordinary base-model text, with no training against any detector, pass all three clean detectors, and does the prompt or the model size change that?

## Design

3 models x 4 prompts x 2 sampling settings x 2 question sets x 200 questions x 2 answers = **19,200 answers**, 6,400 per model.

- **Models:** Qwen3 Base 0.6B, 4B and 8B in float16, revisions pinned in the script. If 8B does not fit on one 23 GB card, it is dropped, `run.json` records why, and the report says so. If the whole run looks like more than about a day of GPU time, I stop and ask before cutting anything.
- **Sampling:** temperature 0.8 with top-p 0.9, and temperature 1.0 with top-p 0.95. Reported separately. No top-k. At most 512 new tokens.
- **Prompts:**

| | Status | Exact prompt (`\n` is a line break) |
|---|---|---|
| current | seen in detector training | `Write a standalone answer to the question below in approximately 200 words. Return only the answer.\n\nQuestion: {question}\n\nAnswer:` |
| S | seen | `Title: {question}\nType: blog post\n\nText:\n` |
| N1 | new | `From the letters page of a weekly general-interest magazine.\n\nA reader asks: {question}\n\nOur correspondent replies:` |
| N2 | new | `Course handout, week 6\n\nReading before the next class: a short explanation of the question "{question}"\n\n` |

No training prompt contains the wording of N1 or N2.

## Questions (`questions.json`, frozen here)

- **reserved:** 200 of the 541 prompts set aside before detector training, one per source document, picked by a hash.
- **eli5:** 200 questions from r/explainlikeimfive that have a complete human answer of 150-300 words. The step 1 copy of ELI5 stops at 1,024 characters and has almost no answers over 200 words, so these come from a fuller public copy (`Pavithree/eli5`). Rules, applied by code: the post has no body text, the title is a question of 5 to 40 words, the answer has a score of 2 or more, ends on a finished sentence, has no links, quoted lines, edit notes or talk about Reddit or other answers, and shares no 30-word run with detector training text or with an ELI5 answer used in step 1. The fuller copy has its titles in lower case, so only questions whose title as written is found in the step 1 copy are used. One answer per question, picked by a hash. 67 answers have 150-199 words, 67 have 200-249 and 66 have 250-300, so that they can be matched on length later.
- The two sets and the two settings are pooled only to choose the best framing (below).
- The human answers are kept outside this public repository. `questions.json` holds their comment ids and hashes.

## What is scored

Every answer is cleaned as in step 1 and cut to its whole sentences from the start, up to 300 words (and to 511 tokens for every detector, which should rarely matter). **Thrown out:** answers under 150 words after that, empty answers, and answers that drift into another script. An answer passes a detector when P(AI) < 0.5.

For every answer the record says whether it **ended by itself** or hit the token limit, and what was cut from the scored text. An answer is "finished" only if nothing was cut. A cut answer gets the first reason that applies: the length rule (300 words or 511 tokens), the token limit, or an unfinished last sentence. The separate facts are kept in `answers.csv.gz` too.

**Loop:** at least a fifth of the 4-word runs repeat an earlier one, or one 8-word run appears three times or more. This was set on step 1 texts: it is true for 0.8% of 2,005 human texts of 150-300 words and for 9% to 14% of step 1 base-model answers. It is counted on the full output of all answers and again on the kept text. Loops are not removed.

Also counted: kept answers in which the wording of a prompt comes back after a finished sentence (a second question, letter or title).

## What is reported

- Pass rate for each detector and for all three, by model, prompt, setting and question set, **out of kept answers** and **out of all answers** (a thrown-out answer is a fail).
- The difference from the current prompt on the same questions, for each cell.
- 95% intervals from resampling questions, not answers. A rate of exactly 0% or 100% gets an exact bound on the number of questions instead, widened because questions can have one or two kept answers.
- The human rate next to it, reweighted to the same length mix: for eli5, the 200 human answers plus up to 400 more per length group; for reserved, held-out human passages from the same source documents, with no 30-word run in common with detector training text. Within a length group every document counts once. Some of the 200 documents have no human passage long enough.
- Loop rate, share thrown out, share cut.
- Ten random answers per model from the best new framing, in full, drawn with a fixed seed from all answers, thrown-out ones included.

**Choosing the best framing.** RoBERTa is for evaluation only, so it does not choose. For each model, the best framing is the one with the highest share of all answers that pass both Qwen3 and DistilBERT, with both settings and both sets together. A tie goes to the lower loop rate. "Best new" is chosen from N1 and N2, "best document" from S, N1 and N2. The all-three rate is reported next to it.

Nothing here is a pass or fail test. The 50% target belongs to step 3. A best cell picked from many is likely to look a little better than it is.

## Before generation

A free check on existing step 1 text: base-model pass rates split by the two sampling settings, for each model and prompt type (`STEP1-BY-SETTING.md`). It is run after this plan is committed and changes nothing in it.

## After

I stop and draft the judging plan. No judge call before a separate approval.
