# Step 2 judging plan

Written on 1 January 2027, before any test A or test B call. Frozen in its own commit together with the pairs, the judge choice and the runner (`freeze.json`). The runner refuses to call a judge if any of them changed or is not committed.

- **Test B, run first:** do the judges prefer real human answers or normal 4B answers?
- **Test A:** does N1, the framing that passes the detectors most often, cost quality against the same normal answers?

## Pairs (`pairs.json`, built by `14_judge_pairs.py`)

| | Test B | Test A |
|---|---|---|
| Side X | the human ELI5 answer | 4B, N1 (letters page), temperature 1.0 |
| Side Y | 4B, current prompt, temperature 0.8 | **the same answer Y as in test B** |
| Questions | ELI5 | the same ELI5 questions |
| Pairs | **106** | **103** |
| Mean words, X and Y | 206 and 202 | 207 and 202 |
| X longer / equal / shorter | 56 / 1 / 49 | 59 / 1 / 43 |
| X passes all three detectors | 74 | 46 |
| Y passes all three detectors | 0 | 0 |

- **Complete answers only, on both sides.** Word counts differ by at most 20% of the longer text. One pair per question.
- **Test B:** of the two normal answers, the one closest in length to the human answer; a tie goes to the lower answer number.
- **Test A:** an N1 answer is complete if it ends by itself, or if the model starts a new letter or question after a complete sentence, which then counts as its end. Few N1 answers are complete and short enough, so 60 more N1 answers per question were generated on our GPUs, next to the 2 from step 2. Of all complete N1 answers of a question that match Y in length, the one with the smallest hash is used.
- **Detector scores choose nothing.** They are read only after every pair is fixed, to split the results.
- The judges see the cleaned text that the detectors score, so both sides have the same layout. They are not told where a text comes from.

**What the pairs leave out.** The results hold for these pairs, not for all answers. Test B has 106 of 200 questions, mostly those with shorter human answers (48 of 67 with 150-199 words, 40 of 67 with 200-249, 18 of 66 with 250-300). Test A uses only complete N1 answers of about 200 words, while most N1 answers run on past 300. One Y answer itself starts a second "Answer:" in the middle; it stays, because Y was fixed by test B.

Of 6,572 N1 answers for the 106 questions, 960 were complete with 150-300 words, and 538 of those also matched Y in length. Three questions had none and are missing from test A. In 31 of the 103 pairs the N1 answer ended because a new letter or question started; in the other 72 it ended by itself.

**What test A mixes.** X and Y differ in both prompt and temperature (N1 at 1.0, normal answers at 0.8). That is the choice a writer would face, but it cannot say which of the two costs quality.

## Judges

`claude-opus-5-5` and `gpt-6.2-sol` (reasoning effort low), if Sol qualifies. If it fails either check, `gpt-5.5` takes its place. The choice is frozen before the first test call and never changed afterwards.

**Qualification of Sol** (`qualification.json`), same prompt, both orders:

1. The 30 held-out pairs and 10 identical answers of `results/grpo-eval-judge-qualification.md`. Pass: at least 29 of 30 right in both orders, and no identical pair counted as a win.
2. The 59 primary pairs of the 4B check, against the stored Opus verdicts. Pass: the same winner on at least 90% of the pairs where both pick one.

**Sol qualified.** It got 30 of 30 held-out pairs right in both orders and counted no identical pair as a win. It agreed with Opus on 40 of the 44 primary pairs where both picked a winner (90.9%), just above the mark: 39 would have failed. GPT-5.5 had agreed on 47 of 49. Sol called 12 of the 59 pairs a tie, GPT-5.5 8 and Opus 5. All 198 calls returned the model string `gpt-6.2-sol`, without a date, so a silent update of that model could not be seen.

**Protocol.** The instruction, layout, settings and letter reading are those of the earlier runs (`scripts/21_pool-tradeoff/judge_pairs.py`, unchanged): "Which of these two answers to the same question is better? Reply with A or B." Each pair goes out in both orders, and a side wins only if both orders name it. Otherwise it is a tie. A reply without a letter is asked once more; if there is still none, the pair is a tie and is counted separately. The model string returned on every call is recorded, and a reply from any other model or version stops the run.

The run order is the order in `pairs.json`: test B first, and a fixed random order of the questions.

The human ELI5 answers, which are public forum posts, are sent to both providers. They stay out of this repository.

## What decides

Read once per test, when all its pairs are judged. An unfinished test gets no decision. For each judge: X's win rate among decided pairs, with a Wilson 95% interval.

**Test B, stop rule.** Human answers clearly lose if the upper end of the interval is below 50% for **either** judge. With 80 decided pairs that means 31 human wins or fewer. Then test A is not run, and the report says that we need human readers.

A loss is not proof of judge bias. These answers only needed a score of 2 on the forum, so some may simply be weaker than a 4B answer. Ten random pairs that the human answer lost go to the study owner to read, outside this repository.

**Test A.** The rule from the earlier runs, for each judge:

- 45% or more: no large penalty seen. If the lower end of the interval is also above 45%, the report says so.
- 35% or less, with the upper end below 50%: a penalty.
- Anything else: inconclusive. Different labels from the two judges give "inconclusive, judges differ".

**N1 next to human.** Because both tests use the same questions and the same Y, N1's win rate is reported next to the human win rate, on the questions that both tests share, with the difference and a 95% interval from resampling questions. 50% would mean a draw with the normal answers; the human rate shows what real human writing gets from these judges. This comparison is described and has no pass mark.

## Also reported

- N1's win rate separately for answers that pass all three detectors and those that do not.
- Ties and missing letters, the win rate with a tie counted as half, and results by which side is longer.
- How often the two judges name the same side.

## Cost

| | Calls | Projected |
|---|---:|---:|
| Sol qualification (done) | 198 | $0.19 |
| Test B, Opus / Sol | 212 / 212 | $2.20 / $0.25 |
| Test A, Opus / Sol | 206 / 206 | $2.14 / $0.25 |
| **Total** | | **$5.04** |

The projection uses the token counts seen on the 4B check, scaled to the length of these pairs, plus 5% for repeated calls.

The hard limit is $9.50 for everything here, qualification and retries included, on one ledger. Each request has its own reservation, and a request that fails in a way that may have been billed stays on the ledger. Before each call the runner reserves a high estimate of its cost and stops if that would pass the limit. If it stops early, the report says so and no unjudged pair is counted as a tie.
