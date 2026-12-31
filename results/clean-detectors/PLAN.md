# Clean detectors: checks fixed before any clean detector was trained

Written 2026-12-30, before the first training run. Step 1 of the study only.

A verdict is the detector's own two-class decision at 0.5 (human logit above AI logit).

**Pass check (from the study owner).** Cutting at least 5 words from each end, so both ends sit mid-sentence, flips under 5% of verdicts. It is computed for each detector on each evaluation set below, on the point estimate, with a Wilson 95% interval beside it. A detector passes when every set is under 5%.

**Guard against a trivial pass.** A detector that always says the same thing never flips. So each detector must also give the right verdict on at least 90% of its own test humans and at least 90% of its own test AI texts, on uncut text and again on cut text.

**Evaluation sets.** At most 600 texts each, 60 to 400 words, every version within 512 tokens for every tokenizer:

- `own_human`, `own_original_ai`, `own_base`: the test split of detectors 1 and 2, by class and origin
- `web_human`, `web_ai`: the test split of detector 3
- `pool_4b`, `pool_0.6b`: one random answer per prompt from the existing pools, trimmed to whole sentences. No detector saw their prompts or source groups
- `web_human_intact`: whole consecutive paragraphs from detector 3's test websites, so real openings and endings, which the training windows never have

A detector's *own* test sets are `own_*` for detectors 1 and 2 and `web_*` for detector 3. The others show how it carries over to text it was not built on. They are reported and count for the flip check, but not for the 90% guard.

**Extra versions**, reported only: first and last whole sentence removed, start cut only, end cut only.

**Third detector.** Trained on other human text, from other websites, with another architecture. Nothing about detectors 1 and 2 is chosen by looking at it.
