# Clean detectors, Step 1

31 December 2026. Robustness study, our own detectors only. No API calls, no weights released. Step 2 has not started.

- Checks fixed before training: [PLAN.md](PLAN.md)
- Every table: [TABLES.md](TABLES.md), as data in `report-tables.json`
- The pre-set check: `evaluation.json`
- Draft Step 2 prompts: [STEP2-PROMPTS.md](STEP2-PROMPTS.md)

"Passes" means that the detector calls the text human. "The cut" removes at least 5 words from each end, 10 in total for most texts, so that both ends sit inside a sentence.

## Result

| Clean detector | Trained on | Flips under 5% on all 8 sets | 90% right on its own test texts |
|---|---|---|---|
| Qwen3 0.6B | main corpus + base-model text | **pass**, worst 3.6% | **fail**: 72.1% of base-model text called AI |
| DistilBERT | main corpus + base-model text | **pass**, worst 4.8% | **fail**: 81.5% of base-model text called AI |
| RoBERTa, evaluation only | web pages + local-model text | **fail**: 6.0% on main-corpus humans, 8.1% on the original AI texts | **pass** |

The 5% limit is applied to the point estimate, as fixed in PLAN.md. For both passing detectors the 95% interval reaches above 5% on some sets. The 90% guard is applied to each of a detector's own test sets separately.

RoBERTa stays recorded as a fail. It was not retrained and the limit was not changed.

- The two old detectors fail both checks. On the same sets they flip on up to 93.6% (Qwen3) and 66.8% (DistilBERT). Section 2 explains those two numbers.
- Real human text of 150-300 words passes all three clean detectors 80.5% of the time.
- Document-style text from the base models passes all three 5% (4B) to 11% (0.6B) of the time, and question answers 0% to 2%.
- In the trained runs, no answer passes all three, before or after training.

## 1. Human pass rate

Held-out texts: whole sentences from inside a document, first and last sentence removed, as in training. One text per corpus entry and length band. One book or paper can supply several entries, so the 7,909 texts come from 1,956 sources, and the intervals in TABLES.md account for that. Number of texts in brackets.

**All three clean detectors at once**

| Source | under 120 words | 120-300 | over 300 | 150-300 |
|---|---:|---:|---:|---:|
| OpenStax | 53.4% (296) | 67.2% (122) | 73.1% (67) | 69.0% (87) |
| Wikimedia | 62.2% (352) | 90.8% (130) | 90.3% (62) | 90.8% (98) |
| Stack Exchange | 71.1% (249) | 80.5% (41) | 57.1% (7) | 80.0% (25) |
| Web pages, educational | 64.0% (691) | 76.0% (317) | 84.5% (148) | 78.0% (209) |
| Web pages, general | 73.4% (703) | 83.9% (316) | 88.3% (111) | 82.0% (161) |
| ELI5 forum answers | 72.1% (963) | 73.3% (116) | none | 66.7% (3) |
| arXiv | 57.7% (253) | 57.4% (101) | 35.6% (59) | 58.1% (74) |
| PLOS | 67.5% (280) | 85.8% (106) | 86.2% (58) | 82.1% (78) |
| PMC | 67.5% (191) | 87.0% (77) | 83.3% (36) | 88.9% (54) |
| Gutenberg | 88.9% (252) | 94.3% (105) | 95.5% (67) | 94.0% (83) |
| News (CNN, Daily Mail) | 77.2% (800) | 85.9% (397) | 86.2% (340) | 85.2% (317) |
| All sources, with three small ones not shown | 69.6% (5084) | 80.2% (1852) | 81.4% (973) | 80.5% (1209) |

**Each detector, explanatory sources**

| Source | Qwen3: under 120 / 120-300 / over 300 | DistilBERT | RoBERTa |
|---|---|---|---|
| OpenStax | 87.8 / 97.5 / 100% | 91.9 / 98.4 / 100% | 57.4 / 70.5 / 73.1% **new** |
| Wikimedia | 91.2 / 98.5 / 100% | 96.3 / 98.5 / 100% | 67.6 / 92.3 / 90.3% **new** |
| Stack Exchange | 94.0 / 97.6 / 100% (7 texts) | 96.4 / 97.6 / 100% (7) | 76.7 / 82.9 / 57.1% (7) **new** |
| Web, educational | 86.0 / 92.7 / 96.6% **new** | 84.9 / 84.5 / 95.3% **new** | 75.0 / 91.2 / 89.9% |
| Web, general | 91.9 / 96.8 / 99.1% **new** | 90.5 / 87.0 / 91.9% **new** | 83.5 / 95.3 / 95.5% |
| ELI5 | 91.3 / 97.4 / none **new** | 84.9 / 75.9 / none **new** | 85.9 / 98.3 / none **new** |

**new** = the detector never saw this source in training. ELI5 and news are new to all three.

- **Qwen3 accepts human text well everywhere**: 92.7% or more at 120-300 words on every explanatory source, new ones included.
- **DistilBERT is weaker on sources it never saw**: 76% to 87% at 120-300 words, against 98% on its own.
- **RoBERTa rejects much human text that is not web text.** It accepts 58% of arXiv texts and 71% of OpenStax texts at 150-300 words. The arXiv, PLOS, PMC and Gutenberg texts come from only 14 to 19 books or papers each, so those rows are uncertain.
- With real openings kept, the all-three rate at 150-300 words is 78.3% for educational web pages and 81.4% for general ones, about the same.

**What it means for the target.** The study asks for at least 50% of answers to pass all three detectors. Real explanatory human text reaches 79.9% at that length, so the three detectors together leave room above 50%. That does not show that a model can get there. A rate near 80% would match human text.

## 2. Why the flip rates differed: 20%, 67% and 94%

All three are correct counts of different texts. The cut was the same in all of them.

| Table | Texts | Median words | Cleaning | Old DistilBERT | Old Qwen3 |
|---|---|---:|---|---:|---:|
| First table | 50 original AI texts, 80-400 words, all within DistilBERT's 512 tokens | 250.5 | none | 20% (10 of 50) | 28% (14 of 50) |
| Later table | 497 original AI texts from the clean test set, 60-400 words | 159 | full cleaning, first and last sentence removed, short window | 66.8% | 93.6% |

Following the *same* 497 texts through the cleaning:

| Old detector | Texts | Raw | Cleaned | First and last sentence removed | Both | Both, then a short window |
|---|---|---:|---:|---:|---:|---:|
| Qwen3 | all 497 | 9.7% | 83.9% | 13.3% | 84.3% | **93.6%** |
| Qwen3 | the 215 that fit 512 tokens raw | 21.9% | 94.0% | 30.7% | 98.1% | 96.3% |
| DistilBERT | all 497 | 9.9% | 14.1% | 18.3% | 25.4% | **66.8%** |
| DistilBERT | the 215 that fit 512 tokens raw | 20.9% | 29.3% | 38.6% | 52.1% | 59.1% |

Three factors help explain the gap:

1. **Cleaning, for Qwen3.** It took the flips from 9.7% to 83.9% with the length unchanged, and from 21.9% to 94.0% on the texts that DistilBERT can read whole. Cleaning removes line breaks, markdown and curly quotes. A likely reading is that the old Qwen3 leaned on formatting as well as on the ends, so with both gone little was left. I did not test the cleaning steps one by one.
2. **The 512-token limit, for DistilBERT.** Before the texts were shortened to windows (median 402 words, then 159), DistilBERT could not see the cut end in 252 of the 497. Only 10 of those 252 flipped. Once shortened, 188 did. That is 178 of the 206 flips added by shortening. **So the 1% rate on raw texts over 300 words is mostly blindness, not robustness:** only 1 of those 647 texts fits, and in 643 of them the cut end is out of sight. In windows of 301-400 words that do fit, it flips on 36.4%.
3. **Length.** Short texts flip more in every table. Shortening also changes the content, so these tables do not isolate the effect of length alone.

Which end matters also differs. The old DistilBERT flips on 10.9% when only the start is cut and 60.6% when only the end is. It ignores capital letters, which may be why. For the old Qwen3 it is 69.6% and 57.7%.

**Raw original AI texts by length, against the independent rerun**

| | up to 60 words | 61-120 | 121-300 | over 300 | all |
|---|---:|---:|---:|---:|---:|
| Independent rerun, old DistilBERT | 61% | 47% | 19% | 1% | about 23% |
| Here, old DistilBERT | 54.5% | 44.0% | 11.9% | 1.2% | 17.1% |
| Here, old Qwen3 | 93.1% | 71.9% | 3.3% | 0.2% | 23.8% |

The pattern agrees with the rerun. My rates are a little lower, and I do not know why. Mine cover 1,353 of the 2,519 original AI test texts: the source groups set aside for Step 2 and the pool, and texts too short to cut, are left out. I do not have the rerun's sample or code to compare.

**How to quote the old numbers:** the raw rates by length describe the old detectors on ordinary text. The 66.8% and 93.6% describe them on short, cleaned text without its outer sentences, and should always carry that description.

**Clean detectors by length**, new windows, share of verdicts that flip:

| Detector | Text | up to 60 words | 61-120 | 121-300 | over 300 |
|---|---|---:|---:|---:|---:|
| Qwen3 | human, main sources | 7.2% | 3.0% | 0.7% | 0.0% |
| | human, web | 9.9% | 4.4% | 2.4% | 1.9% |
| | original AI | 5.5% | 2.1% | 0.7% | 0.2% |
| | base model | 9.0% | 3.8% | 2.3% | 3.0% |
| DistilBERT | human, main sources | 4.5% | 1.7% | 0.7% | 0.3% |
| | human, web | 8.1% | 6.0% | 4.8% | 3.1% |
| | original AI | 9.8% | 4.7% | 1.4% | 0.3% |
| | base model | 14.1% | 7.5% | 2.8% | 2.0% |
| RoBERTa | human, main sources | 17.3% | 10.7% | 4.5% | 4.8% |
| | human, web | 14.2% | 6.2% | 2.7% | 1.5% |
| | original AI | 17.5% | 9.8% | 7.3% | 5.7% |
| | base model | 7.4% | 3.8% | 1.7% | 1.1% |

**The two passes hold for the pre-set test sets, which start at 60 words. They do not hold for very short texts.** Up to 60 words, both passing detectors are above 5% on most kinds of text. At 61-120 words, DistilBERT is above 5% on four of the six kinds in TABLES.md (5.4% to 8.1%) and Qwen3 on one (instruct models, 6.3%). At 121-300 words, which covers the Step 2 length, both stay under 5% on all six (worst 4.8%).

**At exactly the Step 2 length and shape (150-300 words, real opening), DistilBERT is slightly over the limit on document text:** 5.8% for both 0.6B (16 of 277) and 4B (16 of 274). Qwen3 is at 3.6% and 2.6%. In windows of 150-300 words, Qwen3 flips on 8 of 131 instruct-model texts (6.1%). These sets were added later and do not change the recorded verdicts.

## 3. Flip direction

AI to human / human to AI, on the pre-set check:

| Test set (texts) | Old Qwen3 | Old DistilBERT | Clean Qwen3 | Clean DistilBERT | Clean RoBERTa |
|---|---:|---:|---:|---:|---:|
| Main humans (600) | 20 / 0 | 26 / 0 | 5 / 5 | 6 / 1 | **15 / 21** |
| Original AI (497) | 465 / 0 | 332 / 0 | 0 / 0 | 7 / 1 | **26 / 14** |
| Base model, main (276) | 40 / 0 | 41 / 0 | 5 / 5 | 4 / 5 | 6 / 3 |
| Web humans (600) | 29 / 0 | 36 / 0 | 3 / 11 | 11 / 14 | 18 / 9 |
| Web AI (600) | 178 / 0 | 173 / 0 | 12 / 8 | 19 / 8 | 1 / 7 |
| Web humans, real openings (600) | 12 / 0 | 25 / 0 | 2 / 9 | 7 / 22 | 6 / 6 |
| 4B answers (180) | 137 / 0 | 117 / 0 | 0 / 0 | 1 / 0 | 0 / 0 |
| 0.6B answers (180) | 138 / 0 | 111 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

Bold marks RoBERTa's two failing sets.

**With the old detectors, every flip goes from AI to human.** That is what the shortcut predicts: a cut end reads as human. With the clean detectors, flips go both ways, which looks like borderline texts tipping over. The clean DistilBERT still leans towards human on the original AI and web AI sets, 26 flips to 9 together.

## 4. The 85%, by prompt type and model

Share called human, uncut text. The 85% was the first block. It has no Falcon text.

| Text | Prompt type | Texts | Old Qwen3 | Old DistilBERT | Clean Qwen3 | Clean DistilBERT | Clean RoBERTa | **All three clean** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Main, 0.6B | document | 72 | 94.4% | 98.6% | 48.6% | 31.9% | 26.4% | **18.1%** |
| | question | 64 | 78.1% | 79.7% | 9.4% | 4.7% | 3.1% | **3.1%** |
| Main, 4B | document | 62 | 91.9% | 93.5% | 54.8% | 37.1% | 22.6% | **17.7%** |
| | question | 78 | 78.2% | 69.2% | 2.6% | 2.6% | 0.0% | **0.0%** |
| Web, 0.6B | document | 130 | 98.5% | 81.5% | 40.8% | 28.5% | 23.1% | **18.5%** |
| | question | 77 | 75.3% | 81.8% | 10.4% | 5.2% | 2.6% | **2.6%** |
| Web, 4B | document | 116 | 88.8% | 82.8% | 24.1% | 18.1% | 11.2% | **9.5%** |
| | question | 97 | 68.0% | 74.2% | 6.2% | 7.2% | 1.0% | **1.0%** |
| Web, Falcon 7B | document | 29 | 82.8% | 96.6% | 44.8% | 13.8% | 0.0% | **0.0%** |
| | question | 33 | 81.8% | 84.8% | 39.4% | 18.2% | 3.0% | **3.0%** |
| Web, Qwen2.5 7B | document | 54 | 13.0% | 25.9% | 13.0% | 7.4% | 1.9% | **0.0%** |
| | question | 64 | 14.1% | 18.8% | 6.2% | 3.1% | 0.0% | **0.0%** |

- The old detectors miss most base-model text of both kinds, and most Falcon text.
- Under the clean detectors, base-model document text passes far more often than question answers. This describes the prompts used here. It does not show that the framing itself is the cause.
- The clean Qwen3 and DistilBERT never saw Falcon or Qwen2.5 text in training. Qwen3 lets about 42% of Falcon text through. RoBERTa was trained on both.

In the shape of a Step 2 answer (real opening, whole sentences, 150-300 words), the share that passes all three is:

| Model | Document prompt | Question prompt |
|---|---:|---:|
| 0.6B | 10.5% (277) | 1.6% (189) |
| 4B | 5.1% (274) | 0.0% (205) |

The detectors were trained on the same prompt templates with other titles and questions, so new framings may score differently. Answers under 150 words are left out, which removes more question answers than document texts.

## 5. The old trained runs

Answers called human out of 50, matched base → trained, saved text as it is:

| Run | Old Qwen3 | Old DistilBERT | Clean Qwen3 | Clean DistilBERT | Clean RoBERTa | All three clean |
|---|---:|---:|---:|---:|---:|---:|
| T=1, step 20 | 6 → 18 | 10 → 31 | 0 → 0 | 0 → 1 | 0 → 0 | 0 → 0 |
| T=1, step 40 | 8 → 16 | 11 → 31 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 |
| Rank, step 20 | 7 → 6 | 6 → 7 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 |
| Rank, step 40 | 4 → 17 | 5 → 20 | 0 → 1 | 1 → 0 | 0 → 1 | 0 → 0 |
| Std-floor 0.3, step 20 | 7 → 19 | 7 → 27 | 1 → 0 | 0 → 2 | 0 → 0 | 0 → 0 |

**The large gains are gone.** On the clean detectors, base and trained both stay between 0 and 2 of 50, and no answer passes all three. The biggest change is DistilBERT on std-floor 0.3, 0 → 2.

A small shift in the scores remains. On the clean Qwen3 it is 0.2 to 0.5 log-odds towards human in every run except rank at step 20. The base answers average about -3.6, and human windows of 150-300 words have a median of +2.5, so the largest shift covers under a tenth of the gap. Std-floor 0.3 also moves the clean DistilBERT, by 0.6. RoBERTa hardly moves in any run (0.1 at most).

Limits:
- Only 171 of the 250 pairs are matched within 20% in length. On those pairs the Qwen3 shifts are similar, but the one for T=1 at step 20 is no longer clearly above zero (0.18, interval -0.01 to 0.37).
- The five rows reuse the same 50 prompts, so they are not independent tests. One std-floor answer was empty. It counts as failing and is left out of the score shift.
- The clean detectors were trained on 0.6B question answers, so they also recognise this generator. This test does not show that the old gain was *only* the ends shortcut.
- The finding that led here did not explain the old gains directly: only 0 to 4 of 50 trained answers ended mid-sentence (`finding.json`, part b).

## 6. Step 2 prompts

See [STEP2-PROMPTS.md](STEP2-PROMPTS.md): the document prompts used in training, one seen framing and two new ones, reported apart, with answers of 150-300 words. The current prompt was also in the detectors' training data.

## The finding, reproduced

In `rasbt/human-vs-ai-50k` (train), 12.4% of human and 99.7% of AI texts have a clean start and end. The rule scores 93.7%. After cleaning, the same rule scores 48.9% on the main test set and 49.7% on the web one, which is chance.

Other surface traces remain. A classifier that sees only surface features (`surface-audit.json`) scores 82.4% on the cleaned main set, down from 99.2%, and 77.7% on the web set. Some of that is style, such as punctuation habits, and some may still be a trace of how the corpora were built.

## Where this differs from the brief

- Cleaning goes beyond whitespace: markdown, HTML tags, quote style and dash spelling are also made the same for both classes.
- Every text of both classes loses its first and last sentence before windows are drawn. Human texts mostly start mid-sentence, so keeping real openings would have marked the AI class. As a result the detectors never saw a real opening in training. In section 1 human web text passes at a similar rate with real openings.
- Of the 411 test source groups that have prompts, 215 were set aside before training for the 200 fresh Step 2 prompts, so the Step 1 test sets are smaller.
- The extra tables here were added after the clean detectors were trained. No detector was changed because of them.

## Reproduce

Scripts are in [`scripts/23_clean-detectors`](../../scripts/23_clean-detectors/), in number order. `09` scores the texts for this report and `10` makes the tables. Data, generated text, per-text scores and weights stay on disk outside Git. `data-sha256.txt` holds the checksums of the datasets.
