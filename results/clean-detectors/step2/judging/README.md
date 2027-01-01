# Step 2 judging: does N1 cost quality?

1 January 2027. Plan, pairs, judge choice and runner were frozen and pushed before the first test call: [PLAN.md](PLAN.md), `freeze.json`, commit `7cbe2ff`. Verdicts: `test-B.json`, `test-A.json`, `comparison.json`. No text is stored here.

## Result

**Yes, almost completely. Each judge preferred the same model's normal answer to the N1 answer in 100 of 103 pairs; in 99 of them both did.** Real human answers to the same questions, against the same normal answers, win more often than they lose. The judges were asked which answer is better, not which one sounds human, so this is about quality only.

Both tests use the same Y: a complete 4B answer to the current prompt at temperature 0.8.

| Win rate against Y, decided pairs | `claude-opus-5-5` | `gpt-6.2-sol` |
|---|---:|---:|
| **Human ELI5 answers** (test B, 106 pairs) | **63.6%** (54-72), 63 to 36 | **53.6%** (44-63), 52 to 45 |
| **N1, temperature 1.0** (test A, 103 pairs) | **2.0%** (1-7), 2 to 100 | **2.9%** (1-8), 3 to 100 |
| Human answers on the 103 questions of test A | 62.5% (53-72), 60 to 36 | 52.1% (42-62), 49 to 45 |
| N1 minus human on those 103 questions | -61 points (-70 to -51) | -49 points (-59 to -39) |
| N1 answers that pass all three detectors (46) | 0.0% (0-8), 0 to 46 | 2.2% (0-11), 1 to 45 |
| N1 answers that do not (57) | 3.6% (1-12), 2 to 54 | 3.5% (1-12), 2 to 55 |

95% intervals in brackets. The other pairs are ties: 7 and 9 in test B, 1 and 0 in test A.

- **Test B:** the stop rule did not fire. Opus prefers the human answers. Sol sees no clear difference.
- **Test A:** a penalty for both judges under the fixed rule (35% or less, upper end below 50%).
- **N1 loses in both detector groups**, passing or not, and both when it is longer and when it is shorter than Y. With two or three N1 wins in all, the test cannot say whether passing the detectors goes with quality.
- The judges agree. Where both pick a winner, they name the same side in 79 of 91 pairs of test B and 101 of 102 of test A.

## What it means for the target

The target asks for at least 50% of answers passing all three detectors **and** a win rate of at least 47% against the model's normal answers, with the lower end of the interval above 40%. N1 comes near the first half (47% for 4B on ELI5 questions, out of all answers) and fails the second. Human answers reach both halves here: 71% of the 200 pass, and the win rates are 64% and 54%.

The two halves were measured on different samples: detector rates on all step 2 answers, quality only on complete answers of 150-300 words. Of the 103 judged N1 answers, 99 were generated later for this test. The target itself still needs its 200 fresh prompts.

## The judges

`gpt-6.2-sol` replaced GPT-5.5 after it qualified: 30 of 30 held-out pairs right in both orders, no identical pair counted as a win, and the same winner as Opus on 40 of 44 primary pairs (90.9%, mark 90%). One agreement fewer would have failed. 12 of the 59 pairs became ties because its two orders disagreed; GPT-5.5 had 8. All 616 Sol calls returned `gpt-6.2-sol` and all 418 Opus calls `claude-opus-5-5`.

## Limits

- **Prompt and temperature changed together.** N1 ran at 1.0 and the normal answers at 0.8. This test cannot say how much of the loss comes from each.
- **Only complete answers of 150-300 words.** Most N1 answers run on past 300 words and were not judged. In 31 of the 103 pairs the N1 answer ends where a second letter or question starts.
- The human win rate is neither proof of judge bias nor proof that there is none.
- Test B favours shorter human answers, and ELI5 is one forum. The win rate says how these judges see these answers, not human writing in general.
- Only the 4B model was judged.

## Cost

$4.63 of the $9.50 limit: qualification $0.19, test B $2.43, test A $2.01. No reply was unfinished or without a letter.
