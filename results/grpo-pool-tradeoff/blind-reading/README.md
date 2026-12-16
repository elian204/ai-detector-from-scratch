# Blind reading sheet

Fifteen of the 70 primary pairs, for you to read before you see anything about them.

- `reading-sheet.pdf` is the sheet: for each pair, the question and then both answers in full, with the two answers in random order. There are no scores, no verdicts, no ids, and no word counts on it.
- `labels-template.csv` is a blank place to record your pick for each pair (A, B or tie).
- `KEY-open-only-after-labelling.json` is the key. **Do not open it until you have labelled all 15.** It says which answer is which and what the two judges said.

## How the 15 were chosen

By what the two judges (`claude-opus-5-5` and `gpt-5.5`) did with the high answer, the one the Qwen3 detector rates as human:

| stratum | on the sheet |
| --- | ---: |
| both judges preferred the low side | 9 |
| both judges preferred the high side | 4 |
| a tie, or the judges disagreed | 2 |

Within each stratum the pairs were drawn uniformly at random. The order of the 15 pairs is shuffled independently of the stratum, and each pair's two answers are put in random order independently of everything else. The random seed was drawn from the operating system at build time and exists only in the key.

## The pool the 15 were drawn from is narrower than the 70

The sheet is drawn from **46 of the 70** pairs, because 24 carry a cue that would let you guess a pair's side without reading it:

- a markup or typographic feature present in one answer and not the other: markdown bold (14 pairs), a non-ASCII character such as a curly quote or an em dash (9), or math delimiters (1). In this data those features sit on one detector side only, so seeing one would tell you which answer is which;
- word counts that fix the side under the frozen length rule (3 pairs).

A pair can have more than one reason. These are the same cues behind the no-bold split in `ADDENDUM.md`. Because the exclusions change who is left, the stratum mix of the 46 (27 / 11 / 8 across the three strata) differs from the 70 (38 / 15 / 17).

## Reading the result

- The 15 are a stratified sample, not a random sample. They contain a smaller share of ties and splits (2 of 15) than the 70 do (15 of 70), so agreement on the sheet is not an estimate of agreement over all 70. Weight by the stratum sizes if you want one.
- Your tie is not the judges' tie. The judges were forced to choose in each of two orders, and a disagreement between the orders was counted as a tie.
- The exclusions remove the obvious cues, not every possible one. The key records a wider audit of the 46: the remaining features each differ between the two answers in at most nine pairs and are not consistently one-sided, but a few small-count ones lean one way, so a faint residual cue cannot be ruled out.
- `make_reading_sheet.py --include-cue-pairs` draws from all 70 instead.

## Checks the build makes

After writing the PDF the script compares its extracted text, word for word and in order, with the text that should be there, and checks that it has no annotations, outlines, forms, embedded metadata, author, or timestamp. A failed check stops the build and leaves any earlier sheet and key untouched.
