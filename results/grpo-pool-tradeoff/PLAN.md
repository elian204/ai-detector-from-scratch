# Check 1 (stage 1) and item 2: plan

Written and frozen before any judge verdict. `freeze.json` holds the SHA-256 of this file, of `pairs.json` and `primary-pairs.json`, of the input files (pool scores and the two evaluation files), and of the runner `judge_pairs.py` itself. The runner refuses to start if any of them differs from its frozen hash or if a required input is not pinned, and it parses the verified bytes. Its call cache is keyed to the freeze, the inputs, the runner and the request configuration, so a response obtained under anything else can never be reused. There is no option to change the cache, the judges, or to skip the smoke test. `freeze_plan.py` refuses to redo a freeze once any paid call or verdict exists. No training. **Hard cap $15**, a constant in the runner that `--max-usd` can lower but not raise, counted across a durable spend ledger kept outside the cache: a line is written before each request is sent and settled when the reply is read, so a lost reply or a crash mid-call stays counted at its reservation. A verdict is saved to the cache before its ledger line is settled, and the runner refuses to start if the ledger records a paid call whose verdict is missing from the cache, so a verdict cannot be quietly re-rolled. `freeze_plan.py` also refuses while a judge process holds the ledger lock, and the runner verifies the freeze once and uses that one snapshot for the whole run.

Choices I made where the instructions were silent are marked **[analyst choice]**. They are fixed here, before any verdict, so they cannot be tuned afterwards.

## Approval and cost

You authorized the run once the API keys are in place, within the $15 cap. The runner prints the projected cost, and the amount already spent or at risk, before the first paid call. After the run the cost is reported, and nothing further runs, stage 2 included, without a separate OK from you.

## Question

Do base-pool answers that the frozen `qwen3-variable` detector rates as human (sigmoid(z) > 0.5, written "passing", z being the raw human-class logit, before temperature) pay a quality penalty against non-passing answers of similar length, as judged by two judges that are not the detector?

## Pair sets

**Primary** (`primary-pairs.json`). For each prompt with at least one answer with sigmoid(z) > 0.5 (z > 0):

- high = the answer with the highest raw z (a tie goes to the higher pool index);
- low = the answer that does **not** pass on raw z (z <= 0), is not empty, and is closest in word count to the high answer, provided its word count is within 20% of the high answer's: |words(low) - words(high)| <= 0.2 x words(high). A tie in closeness goes to the lower pool index. The prompt is skipped if no such answer exists. **[analyst choice: "non-passing" is read on raw z, not on DistilBERT.]**

Each high answer is marked for whether it also passes DistilBERT (P(human) > 0.5). The marking is metadata and is never shown to a judge.

Size, from the saved scores: 91 prompts have a passing answer, 70 give a pair, 21 are skipped for having no non-passing answer inside the band, and 60 of the 70 high answers also pass DistilBERT (10 do not).

**Secondary** (`pairs.json`). The literal 103 pairs frozen in the previous step: highest against lowest answer, within the band (longer answer at most 1.2 times the shorter), under raw z, under DistilBERT, and under whitespace-flattened z. Digest `ce336482604b3ae9b913fa4f7b4ee015c58eb4b4bc4ea0773520921a31eb9494`.

A physical pair that appears in both sets (17 do) is judged once, and each set reads that one verdict from its own high side. There are 156 distinct pairs.

## Judges and protocol

`claude-opus-5-5` (Messages API, `max_tokens` 1024, no temperature) and `gpt-5.5` (Responses API, reasoning effort low, `max_output_tokens` 1024, `store` false), both orders, agreeing verdicts only. Check 1 always runs exactly these two judges.

- Prompt text: "Which of these two answers to the same question is better? Reply with A or B."
- Layout: instruction, blank line, question, blank line, `A: ...`, blank line, `B: ...`. This is a reconstruction; the original whitespace is not recorded.
- Reading a reply (the **documented** reading): first nonempty line, markdown bold removed, must open with A or B. No letter: retried once with a fresh call; a second miss stays a missing letter. A reply that did not finish (token limit, refusal, cut-off) counts as no letter. For `gpt-5.5` only the final message block is read.
- A side wins only when both orders name the same answer. A tie verdict, a missing letter, or two orders naming different answers is a tie.
- The **strict** reading (sensitivity row only): the first line must be the letter followed by nothing but `.`, `:`, `)` or `!`. It re-reads the same replies, with no extra calls.
- For each judge the output counts every pair as decided, `orders_disagree` (both letters present, naming different answers), `tie_verdict`, or `missing_letter` (a final parse failure), so parse failures are reported apart from disagreements. Neither triggers extra sampling, and nothing is excluded after the fact.

## What is reported for check 1

For each set and each judge: high-side wins, losses, ties; win rate = wins / (wins + losses) among decided pairs; Wilson 95% interval. Each judge's denominator is its own decided pairs; neither judge is restricted to the pairs both decided. Sets: primary; primary split by whether the high answer also passes DistilBERT; secondary under raw z, under DistilBERT, and under flattened z.

Length control, on every set: the same numbers split by whether the high-score answer is the longer or the shorter of the pair (equal-length pairs on their own), plus the mean word difference, high minus low, over all pairs and over decided pairs.

The split of the primary set by DistilBERT pass is descriptive only. Its failing side has 10 pairs before ties, so it cannot carry a conclusion.

## Decision rule (primary set, documented reading of the letters)

Applied to each judge separately, on its win rate among decided pairs:

- **win rate >= 45%**: no meaningful quality penalty for passing answers;
- **win rate <= 35% and the Wilson 95% upper bound below 50%**: a penalty;
- **otherwise**: inconclusive.

The thresholds apply at every positive number of decided pairs, zero decided pairs is inconclusive, and the number of decided pairs always accompanies the label. A win rate of 45% or more counts as no meaningful penalty on the point estimate alone. A penalty needs both a point estimate of 35% or less and a Wilson 95% upper bound below 50%.

The combined label is the shared label if both judges give the same one, and "inconclusive (judges differ)" otherwise. **[analyst choice: the instructions give the rule for one win rate; this is how it is applied to two judges.]** An inconclusive result goes back to you; stage 2 (the wider fallback pairs) is not run on any other trigger.

## Item 2

The 100 evaluation pairs: L9 step 20 and L7 step 40, 50 each, trained answer against its matched base answer, the same texts the stored Opus verdicts were made on.

- **Headline:** both runs pooled with the empty L9 answer excluded (99 pairs). Sonnet's own trained-win rate among decided pairs (both orders agree), with a Wilson 95% interval, next to Opus's, for stored Opus and for fresh Opus. Each run on its own, and the same numbers with the empty answer included (100 pairs), are reported alongside.
- **Fresh Opus:** `claude-opus-5-5` rerun on the same 100 pairs, both orders, with the same reconstructed layout and letter protocol as check 1. Only responses obtained under this freeze are used, including when an interrupted run is resumed. Fresh against stored Opus is the Opus self-agreement benchmark (the "noise ceiling" you asked for): an empirical measure of how well Opus agrees with itself on these pairs under this layout, not a mathematical limit.
- **Sonnet:** `claude-sonnet-5-5` with the instruction in `grpo-sonnet-json.md` ("Which of these two answers to the same question is better? If they are equally good, choose tie."), the reconstructed layout, a JSON schema `winner` in A, B, tie, no tools, no temperature, `max_tokens` 1024, both orders. A missing JSON winner is retried once, and a persistent failure counts as a tie. The pair is a tie unless both orders name the same answer.
- **Agreement, second:** Cohen's kappa over the three outcomes (trained, base, tie), with raw agreement and the always-base baseline for context. Stored Opus gives 35 base wins of 50 in each run (70%); with the empty L9 answer excluded it is 69 of 99 (69.7%), and Opus's trained-win rate among decided pairs is 26 of 95 (27.4%). Reported for Sonnet against stored Opus, Sonnet against fresh Opus, and fresh Opus against stored Opus.
- **Empty answer:** L9's trained answer for `validation-00018` is empty. The primary numbers exclude it.

## Model ids

Every response's returned model id is recorded next to the id requested, including the smoke calls, and the report covers every response obtained under this freeze. The ids returned in October were `claude-opus-5-5`, `gpt-5.5-2026-04-23` and `claude-sonnet-5-5`. Any other returned id is flagged in the output and in the write-up. A flag does not stop the run, all returned versions stay in the primary analysis, and no pair is rerun selectively.

## Cost

Projected from token counts and from per-call costs seen in October; an estimate, not a bound. Each call reserves an allowance before it is sent: the prompt's UTF-8 byte count (a token is at least one byte), 2,000 tokens for the request wrapper and any structured-output instructions the provider adds, and the full 1,024-token output cap (which includes reasoning tokens for `gpt-5.5`). The allowance is not a guarantee, so the usage each reply reports is counted the moment it arrives, at the rates in the notes. No caching is requested; if cached tokens ever appear they are charged at or above the listed rates (OpenAI cached tokens at the full input rate, Anthropic cache reads at 0.1 and writes at 2 times the input rate), which can only overstate the cost, and the call is flagged in the audit. If the cumulative cost plus the allowance would pass $15 the runner stops and keeps the finished calls; it never records an unjudged pair as a tie. Only HTTP 429, 502, 503 and 529, which are refused before any generation, are retried. A 500, a 504 or 408, a network error, or an unreadable 200 is not retried, because it may have been billed; it stays on the ledger at its reservation, and resuming sends it again, which is counted too. Any other readable 4xx refusal is not billed and is released.

## Known limits, fixed in advance

- Both-order agreement removes slot preference. It does not remove a consistent preference for length, formatting, or style in either judge.
- The prompt layout and the HTTP request shapes are reconstructions. The runner makes one smoke call per model on an unambiguous question, with a single attempt and no way to skip it, and stops unless the reply is a clean letter B.
- Raw z falls with length inside a prompt, and the primary pairs differ in length by a median of about 11 words; the length control above is there for that reason and is not a correction.
- The Qwen3 detector reads layout, so "passing" depends on whitespace as well as wording.
- Of the 70 primary pairs, 60 high answers also pass DistilBERT. The result therefore cannot separate a Qwen-specific quality effect from a preference shared by both detectors, or from residual length differences.
