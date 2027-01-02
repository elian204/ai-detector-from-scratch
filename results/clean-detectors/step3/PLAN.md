# Step 3 plan: fine-tune a writer on human answers

2 January 2027. Approved through stage 1, with additions. This commit freezes it: it was made before any training and before the chooser was run. No paid call is part of it.

**Question.** Prompting alone gave text that often passes our detectors but loses on quality (N1: 2-3% wins). Human answers do both. Does a base model trained on good human answers get closer to them?

**Limits that stay.** Only our own detectors. No weights, adapters, human texts, usernames or keys leave our machine, except the judged pairs, which go to the two judges. RoBERTa is evaluation only and chooses nothing. No detector and no judge is used in training.

## 1. Data

**6,667 questions with human answers are left for training.** The data is built and the files are fixed by their hashes in `dataset.json`.

| Reddit community | Training answers | Validation answers |
|---|---:|---:|
| explainlikeimfive (ELI5) | 4,092 | 194 |
| askscience | 1,600 | 69 |
| asksciencefiction | 389 | 19 |
| askengineers | 178 | 4 |
| askphilosophy | 137 | 2 |
| askculinary | 53 | 3 |
| askanthropology | 53 | 2 |
| askphysics | 52 | 4 |
| asksocialscience | 50 | 1 |
| askacademia | 46 | 1 |
| askbaking | 12 | 1 |
| askcarguys | 5 | 0 |
| **Total** | **6,667** | **300** |

After the quality filters there were 8,466 answers with a score of 5 or more, and 5,684 with a score of 2 to 4. The rest was lost to overlap with earlier tests, near-repeats and the other parts below.

They come from the ELI5 dataset already used in step 2 and from Stanford's SHP dataset. We take nothing written after 29 November 2022, just before ChatGPT. That makes AI-written answers unlikely, but nobody can prove who wrote them.

**Quality filters.** A real question of 5-40 words. 150-300 words, ends with a complete sentence, no links, edit notes, quotes, user names or talk about Reddit. One answer per question: the highest-scored one that passes. Titles lose tags such as "ELI5:" and "Explain like I'm five:". Paragraphs are kept.

**Split, in this order, before training:**

| Part | Size | From |
|---|---:|---|
| Final test questions | 200 | ELI5, score 5 or more, chosen by hash |
| Writer, validation | 300 | score 5 or more, all sources |
| Writer, training | 6,667 | score 5 or more, all sources |
| Informal human answers for the detectors in stage 3 | 3,000, plus 300 for validation and 683 in reserve | score 2 to 4, never shown to the writer |

**No overlap.**

- **Texts:** an answer is dropped if it shares 30 words in a row with any detector training text, or 15 with any step 1-2 test text, human or generated.
- **Questions:** dropped if they are the same as, or close to, any earlier test question. That covers all questions of steps 1 and 2, the questions behind every ELI5 test answer, the reserved prompts, and the questions used to qualify judges and chooser.
- **"Close"** means a similarity of 0.65 or more, measured by a small sentence model (MiniLM). I read pairs around this limit: above 0.7 they often ask the same thing, below 0.65 they mostly share only a topic. A rare paraphrase can still slip through.
- **Between the parts:** the same 0.65 limit for questions, and no shared run of 15 words between answers. The earlier part in the table keeps its text. Inside a part, one question is kept from each group with similarity 0.75 or more.

The repository gets counts and file hashes only. The lists stay private.

## 2. Training

| | 4B | 8B |
|---|---|---|
| Model | Qwen3-4B-Base | Qwen3-8B-Base |
| **Number format** | **float32** | **bfloat16**, LoRA weights in float32 |
| Weights in memory, of 22 GB | 15 GB | 15 GB |
| Time for 3 rounds over the data, rough guess | 6 hours | 14 hours |

- **Why these formats.** The overflow happened in float16, which ends at 65,504. float32 and bfloat16 both reach about 10^38. 8B does not fit in float32 on one card. Our cards only imitate bfloat16, so it is slow, but it runs. On 60 human answers the formats give almost the same loss (within 0.002).
- **Text shown to the model:** `Question: {question}\n\nAnswer: {human answer}` and the end mark. The answer keeps its paragraphs. It learns only from the answer and the end mark, so it also learns to stop. The prompt says nothing about style or detectors.
- **LoRA:** rank 16, alpha 32, dropout 0.05, on all attention and feed-forward layers. Learning rate 1e-4 with a short warm-up (3% of the steps) and then a straight decline to zero, no weight decay, gradients clipped at 1, batch of 16 built up one text at a time, gradient checkpointing, seed 17. One run per model.
- **Number of rounds over the data (epochs):** every model is trained for 3 rounds. After each round I measure the loss on the 300 validation answers, and the round with the lowest loss is kept; in a tie, the earlier one. No detector score, judge verdict or chooser score is looked at for this. If round 3 is the lowest, it is kept and no fourth round is added.
- **Sampling:** the kept round is merged into the base model and sampled in float16, as in step 2. Its validation loss must stay within 0.01 of the one in training.
- **Test first:** the longest texts go through full training steps, validation, saving, merging and sampling. Memory and time above are guesses until this passes. Training stops at the first loss or gradient that is not a finite number. If 8B does not fit or fails, we go on with 4B and say so.

## 3. Stage 1, free, then stop

- **Questions:** the 106 of test B, for development only.
- **Answers:** 16 per question for each writer at 0.8/0.9, 0.9/0.95 and 1.0/0.95 (temperature / top-p).
- **Order on the GPUs:** 4B first. 8B starts only on a card that the credit-pooling project neither uses nor waits for. If 8B has not started when 4B's stage 1 is done, 4B is reported alone and everything stops. The untrained 8B is then left out too.
- **Control:** the untrained 4B and 8B with the same prompt and settings, 4 answers per question. Without it we could not tell the effect of training from that of prompt and temperature.
- **A finished answer** ends by itself with a complete sentence, has 150-300 words, no loop, and fits every detector without being cut. **Everything else counts as a fail.** The step 2 rule, which allowed cuts, is shown next to it.

Reported for each writer and setting: the pass rate for each detector and for all three, **out of all answers (the main rate) and out of finished answers only**. The second can be compared with step 2, so the step 2 answers of 4B to the same 106 questions, for all its prompts, are shown with the same definition of finished. Also loops, thrown-out and unfinished answers, each with its reason; and the human answers to the same questions.

**Copying check.** Share of all answers with a 15-word run from the writer's training text, or from the human answer to the same question. For scale: 6 of the 16,036 step 2 answers shared such a run with a first pool of 8,467 human answers. Those human answers are now excluded, so the match rate by chance is close to zero. Above 2%, a writer and setting cannot go to stage 2.

**Ten random answers per writer in full,** drawn by hash at that writer's best setting. They go into the repository only if they have no copied run and no username. Otherwise you get them privately and the repository says so.

**What choosing does to the detectors.** For each question, writer and setting I take the first eight finished answers. One is chosen by hash and one by the chooser. Shown side by side: how often each passes each detector and all three, out of 106 questions, where a question without a finished answer is a fail. The average of the eight is shown too, because it is what choosing by hash gives on average, without the luck of one draw. I compare best of 8 with that average, question by question, with a 95% interval. If the whole interval is below zero for passing all three, the chooser throws out answers that the detectors call human more often than others. This changes nothing in the choice below; you see it before deciding on stage 2.

**How the writer and the temperature are chosen, fixed now:**

1. A combination of writer and setting is out if more than 2% of its answers fail the copying check. If none is left, stop.
2. For each one left, count the answers that are finished and pass both Qwen3 and DistilBERT, out of all 1,696 (106 questions, 16 answers).
3. Of those with at least 50%, take the one whose finished answers get the best average score from the chooser. Each question counts the same. A question without a finished answer gets the lowest score seen in stage 1.
4. If none reaches 50%, take the one with the highest rate from point 2.
5. If the chooser failed its check, take the one with the highest rate from point 2 in every case.
6. In an exact tie: 4B before 8B, then the lower temperature. If no answer at all is finished, nothing is chosen.

If only 4B was run, the same rule picks the temperature. RoBERTa is only reported. Then I stop and report.

**Chooser:** `Skywork-Reward-V2-Qwen3-8B`, a free reward model on our own GPU, in its published format (bfloat16). It sees only the question and the answer, and the higher score wins. Before it is used it must pass three checks on stored pairs, at no cost. These marks were fixed before it scored anything:

| Stored pairs | Mark |
|---|---|
| 30 held-out pairs, one answer with a planted error | picks the correct one in at least 27 |
| 40 pairs of earlier 4B answers where Opus and Sol named the same winner | names it too in at least 26 |
| **106 pairs of test B, human against normal answer** | **picks the human answer in at least 45%, so 48 or more** |

For the 106 pairs I report its rate next to Opus (64%) and Sol (54%, both without the pairs they called a tie), and how often it agrees with each judge, out of the pairs that judge decided. Also how often it picks the longer answer.

**If it fails any check, it is not used.** Then stage 1 reports the hash version only, and I propose another chooser with its cost. To have numbers for that proposal I run `Skywork-Reward-V2-Llama-3.1-8B` on the same pairs, which is free, but I do not use it before your yes.

## 4. Stage 2, paid, only after your yes

**Y is the same normal 4B answer as in tests A and B**, with the same two judges, the same instruction and both orders. Pairs, chooser, judges and runner are frozen in a commit before the first call.

**X, two versions of one writer, from the same answers:**

- As in tests A and B, X and Y may differ by at most 20% in length. Up to 64 new answers are made per question, and the first eight that are finished and fit are used.
- **Hash:** one of them chosen by hash. **Best of 8:** the chooser's favourite. If a question has fewer than eight, both versions use what there is, and the report says how often.
- A question without any usable answer counts as a loss and as a detector fail. I also give the win rate on real pairs only, and the share of all answers that were usable.

Wins are counted as before: a side wins if both orders name it, anything else is a tie, and the win rate leaves ties out.

**Joint figure:** how often the same answer passes all three detectors and beats the normal answer, out of all 106 questions. For humans and N1 it comes from the stored verdicts:

| Same answer passes all three and wins | Opus | Sol | Both judges |
|---|---:|---:|---:|
| **Human** | 47 of 106 (44%) | 36 of 106 (34%) | 35 of 106 (33%) |
| N1 | 0 of 103 | 1 of 103 | 0 of 103 |

**What decides:**

- Best of 8 wins under 25% with both judges: **stop, and write up a negative result** for this writer and this way of choosing.
- A version wins at least 45% with both judges, and at least 45% of its 106 answers pass both Qwen3 and DistilBERT: I suggest stage 3 with it. All three are reported, but RoBERTa chooses nothing. If both versions do, the one with the higher win rate from its stricter judge; in a tie, hash.
- Anything between: you get the numbers and decide.

**Cost:** about $4.90, twice what test B cost for the same number of pairs. Hard cap $10 on a new ledger, retries included. That is enough for one writer, not for both. An unfinished run gives no decision.

## 5. Stage 3, only if stage 2 looks good

**Final test, 200 fresh ELI5 questions.** Writer, setting, version, chooser, judges, questions and runner are frozen in one commit first.

- **X:** one answer per question (hash version), or eight of which the chooser takes one (best of 8). No second tries and no length matching.
- **Y:** fixed after X. A normal answer of the same base model, current prompt at 0.8/0.9, the closest in length of the first eight finished ones, in at most 64 tries. Pairs more than 20% apart are still judged, and also reported apart.

Target, unchanged, both parts needed:

1. At least 50% of the 200 answers pass all three detectors. A question without a finished answer is a fail. For best of 8, the rate over all 1,600 answers is reported next to it.
2. Both judges give 47% or more, with the lower end of the 95% interval above 40%. A missing X is a loss. With 180 decided pairs this needs 85 wins (47.2%).

The human answers to the same 200 questions are scored by the detectors for free. Judging costs about $4.60, or $9.20 with the human answers too. I ask before paying.

**Then harden the detectors.** Copies of Qwen3 and DistilBERT are trained again, with all their old data plus two additions of equal size and length: this writer's answers to the 3,000 questions set aside above, as AI, and the human answers to those questions. For each question the writer's first finished answer within 20% of the human length is taken, in at most 64 tries; otherwise the whole pair is replaced from the reserve. This tests whether informal human text in the training prevents the fault of the novelty test. Qwen3 trains in float32. The originals stay, and RoBERTa is not retrained.

Tested on the 200 final answers and on human text that no copy saw. The main measure is passing both detectors. Human text is the average of the three sets of the novelty test. Fixed reading:

- **Caught:** the writer's pass rate falls to half or less, while the human average falls by at most 5 points and no human set by more than 10.
- **Not caught:** human text holds, but the writer's rate does not fall to half.
- **No answer:** human text falls more than that, or a copy fails in training.

Also reported: each detector alone, and answers of the other writer and N1, to see whether the copies learned more than this one writer.

## Limits known now

- The base models have probably read much of Reddit already, so the copying check cannot see everything they remember, and "fresh" means fresh for our training, not for the base model. The normal answers come from the same base model, so the comparison stays fair.
- The 106 questions are used to choose the setting, so stage 2 may look slightly too good. Only the final test settles the target.
- One training run per model, and mostly one forum.
- If 8B is chosen, its stage 2 result mixes size and training, because Y comes from 4B.
- If 4B and 8B both train well, only one of them is judged.
- High community scores mean popular, not always correct.
