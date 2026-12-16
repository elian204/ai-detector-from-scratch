# Addendum, 2026-12-16: two descriptive splits of the primary set

Written and committed **before the first paid call**. At the time of writing the spend ledger is empty or absent and no verdict exists.

This file is **not part of the freeze**: `freeze.json` does not list it and `judge_pairs.py` does not read it. It changes nothing in [`PLAN.md`](PLAN.md). The pair sets, the judges and protocol, what is reported, the decision rule (applied to the whole primary set only) and the cost cap are exactly as frozen.

## The two splits

Both are subsets of the 70 primary pairs (`primary-pairs.json`). They are descriptive. **No decision-rule label is assigned to either split, and neither can trigger stage 2.** Each is reported with the same numbers per judge that the whole primary set gets:

- high-side wins, losses, ties;
- the win rate among decided pairs, with a Wilson 95% interval;
- the same numbers split by whether the high answer is the longer or the shorter of the pair, and the mean word difference (high minus low), over all pairs and over decided pairs;
- the documented reading of the letters, with the strict reading as a sensitivity row.

| split | definition | pairs |
| --- | --- | ---: |
| `no_bold` | neither answer of the pair contains the two characters `**`. Testing for paired `**...**`, or for `__...__`, instead gives the same set. | **56** of 70 |
| `clean_contrast` | the high answer passes raw z (z > 0), flattened z (> 0) and DistilBERT (P(human) > 0.5), and the low answer fails all three (z <= 0, flattened z <= 0, DistilBERT <= 0.5) | **47** of 70 |

33 pairs are in both splits. Your counts, 56 and 47, are confirmed. For `clean_contrast`, 60 of the 70 high answers pass all three scorers and 55 of the 70 low answers fail all three; 47 pairs have both.

The exact membership is fixed in [`addendum-splits.json`](addendum-splits.json), SHA-256 `693d478d00c8bae71d8b4bbfdf2ddee0fed3fa61d4a3857d6adaf287e4c94861`, produced by `scripts/21_pool-tradeoff/addendum_splits.py declare` from the frozen `primary-pairs.json` and its stored scores.

## How the numbers are computed

After the run, `addendum_splits.py report` reads `check1-verdicts.json` and tallies each split with the runner's own counting functions, unchanged. It is a separate script because the runner is pinned in `freeze.json` and is not edited. The report goes to `addendum-splits-report.json`.

## Reading these splits

Small samples: a Wilson 95% interval on 47 or 56 pairs, before ties are removed, is wide, and the two splits overlap in 33 pairs, so they are not independent checks. They separate pairs where the detectors agree on the contrast, or where the text carries no markdown bold, from the rest. They are not a second test of the primary question.
