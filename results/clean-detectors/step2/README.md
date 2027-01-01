# Clean detectors, Step 2: prompt and size test

31 December 2026. Robustness study with our own detectors only. No training, no paid calls, no weights released.

- Plan, committed before any text was generated: [PLAN.md](PLAN.md) (commit `7b24c0a`)
- Every table: [TABLES.md](TABLES.md), as data in `tables.json`; one row per answer, without the text, in `answers.csv.gz`
- Thirty random answers in full: [SAMPLES.md](SAMPLES.md)
- Free check on Step 1 text: [STEP1-BY-SETTING.md](STEP1-BY-SETTING.md)
- Judge test: [result](judging/README.md), [plan](judging/PLAN.md). Novelty test: [result](../novelty/README.md), [plan](../novelty/PLAN.md)

"Passes" means that the detector calls the text human. All 19,200 planned answers were generated. 16,036 were kept and scored; the other 3,164 were thrown out (nearly all for being under 150 words) and count as fails.

## Result

**A base model with no training against any detector passes all three clean detectors in 26% to 49% of its answers, with one new prompt and the looser sampling setting.** Human text with the same mix of lengths (three bins) passes in 71% to 75%.

Share of ALL answers that pass all three (a thrown-out answer is a fail), temperature 1.0 / top-p 0.95, 400 answers per cell:

| Questions | Model | current (seen) | S, blog post (seen) | N1, letters page (new) | N2, course handout (new) | Human, same length bins as N1 |
|---|---|---:|---:|---:|---:|---:|
| reserved | 0.6B | 0.8% | 2.8% | **32.5%** (28-37) | 18.8% | 74.7% |
| reserved | 4B | 2.0% | 1.2% | **25.8%** (21-30) | 13.8% | 74.7% |
| reserved | 8B | 0.5% | 1.8% | **28.5%** (24-33) | 11.5% | 74.8% |
| ELI5 | 0.6B | 4.5% | 15.5% | **49.0%** (44-54) | 23.5% | 71.5% |
| ELI5 | 4B | 7.2% | 9.0% | **46.8%** (42-52) | 22.5% | 71.4% |
| ELI5 | 8B | 0.5% | 7.2% | **43.5%** (38-48) | 16.2% | 71.6% |

At temperature 0.8 / top-p 0.9 the same rate is 0% to 2% in every cell. Of the 1,560 answers that pass all three, 19 come from that setting.

Out of kept answers only, N1 at temperature 1.0 passes in 27.8% to 37.5% (reserved) and 51.6% to 53.4% (ELI5).

## What it shows

1. **Sampling matters a lot.** Almost nothing passes at temperature 0.8, with any prompt. Leaving out the answers with loops does not change that: the rest pass 0.3% of the time (17 of 5,983 kept answers).
2. **Prompt wording matters a lot too, but only at temperature 1.0.** There N1 beats the current prompt by 24 to 45 points on the same questions. It is the best new framing and the best document framing for all three models.
3. **A larger model showed no advantage with N1.** At temperature 1.0 the N1 rates of the three models are within 7 points of each other on each question set, and 0.6B is highest on both.
4. **Passing is not quality.** Text that is wrong or makes little sense passes too. In the samples, 0.6B explains gravity through "quantum states" and a combination lock, and all three detectors call it human (0.6B, answer 6). The judges are needed before any of this counts as good writing.

## Each detector, N1, temperature 1.0, out of all answers

| Questions | Model | Qwen3 | DistilBERT | RoBERTa (evaluation only) |
|---|---|---:|---:|---:|
| reserved | 0.6B / 4B / 8B | 67.0 / 60.5 / 54.2% | 45.2 / 40.0 / 39.0% | 56.0 / 45.8 / 44.5% |
| ELI5 | 0.6B / 4B / 8B | 83.2 / 83.5 / 78.2% | 58.8 / 54.8 / 52.8% | 69.8 / 67.2 / 66.0% |
| Human, reserved, 150-300 words | | 98.8% | 97.4% | 77.6% |
| Human, ELI5, 150-300 words | | 98.6% | 73.7% | 95.2% |

DistilBERT rejects the most model text. It also rejects 26% of human ELI5 answers, a source it never saw. RoBERTa rejects 22% of the human passages behind the reserved questions. Human rates give every source document the same weight.

## Loops, thrown-out and cut answers

Ranges over the three models and both question sets.

| Prompt | Temperature | Loops, full output | Thrown out | Kept answers that were cut |
|---|---|---:|---:|---:|
| current | 0.8 | 0.5-3.5% | 21-49% | 2-30% |
| current | 1.0 | 0.5-1.5% | 28-38% | 9-44% |
| N1 | 0.8 | 33-60% | 5-23% | 70-84% |
| N1 | 1.0 | 0.8-2.8% | 8-16% | 80-91% |

- N1 rarely finishes inside 300 words, so most of its scored texts are the opening, up to 300 words, of something longer. At temperature 1.0, finished and cut 4B answers pass at similar rates (25% and 28% reserved, 54% and 53% ELI5), but with only 52 finished answers per set a gap of 10 points could be hidden. For 8B on the reserved questions, finished ones pass less (17% against 36%, 70 finished answers).
- After the answer, some texts seem to start a second letter or question: 3% to 10% of kept N1 answers at temperature 1.0, up to 26% at 0.8.

## Limits

- **"New" and "better" are mixed.** The detectors saw the current prompt and S in training, and never saw N1 or N2. Part of the N1 gain may be that the detectors do not know this style, rather than that the text is more human. A detector trained on N1 text might catch it.
- N1 at temperature 1.0 is the best of eight prompt and setting combinations, so its rate is likely a little high.
- The reserved questions are templated ("Which core ideas help explain ...") and some topics are vague. The ELI5 questions are real. That may be why their rates differ.
- ELI5 human answers come from one forum, and only answers with a score of 2 or more were used.
- RoBERTa stays recorded as a fail on two flip-rate sets from Step 1. It chose nothing here.

## Checks

- Every pass rate for the current prompt and N1 was counted again from the raw answers and scores by separate code, and matches. The public per-answer file agrees with the raw scores for every answer.
- 19,200 different answer ids, 6,400 per model, all three detectors present for every kept answer.
