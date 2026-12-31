# Step 2 prompts: draft, nothing has been run

Written 31 December 2026 as a proposal. **Replaced by the frozen plan in `step2/PLAN.md`**, which changes N1 to a weekly general-interest magazine and adds a second question set, two sampling settings and two answers per question.

## Document prompts the detectors were trained on

Base-model text (Qwen3 Base 0.6B and 4B) in the AI class of all three clean detectors came from these four document prompts, picked at random with equal chance:

| | Prompt, up to the point where the model continues |
|---|---|
| D1 | `# {title}` |
| D2 | `{title}`, blank line, `Introduction` |
| D3 | `The following passage is taken from {genre} about {topic}.` |
| D4 | `Title: {title}`, `Type: {genre}`, blank line, `Text:` |

- For the clean Qwen3 and DistilBERT, `{genre}` was one of: a forum post, an introductory textbook, an encyclopedia article, an older book, a research paper, a journal article, a blog post.
- For the clean RoBERTa, it was one of: a web article, an educational website, a blog post, a magazine article.
- RoBERTa's AI class also has text from two instruct models (Qwen2.5-7B-Instruct, Falcon-7B-instruct) asked to `Write {genre} of about {words} words titled "{title}". Plain prose, no headings or lists.`

The question prompts in training were `Write a standalone answer to the question below in approximately {words} words. Return only the answer.` (the current prompt), `Question: ... Answer:`, `Q: ... A:` and the bare question. So **the current prompt is also a seen prompt.**

## Proposed framings for Step 2

The current prompt is the baseline. S, N1 and N2 are the three document framings.

| | Status | Prompt |
|---|---|---|
| Current | seen | `Write a standalone answer to the question below in approximately 200 words. Return only the answer.` + question + `Answer:` |
| S | seen (D4) | `Title: {question}` / `Type: blog post` / `Text:` |
| N1 | new | `From the letters page of a popular science magazine.` / `A reader asks: {question}` / `Our correspondent replies:` |
| N2 | new | `Course handout, week 6` / `Reading before the next class: a short explanation of the question "{question}"` |

- Seen and new framings are reported in separate tables and never pooled.
- Every answer, from every prompt, is cut to its whole sentences from the start up to 300 words. Answers under 150 words are thrown out, and their share is reported for each prompt. Base models rarely stop on their own under a document prompt, so throwing out every answer over 300 words would remove most document text.
- "New" means new wording and a new setting. The generating models, 0.6B and 4B, are not new to the detectors. The 8B model is.
- All framings give the model the question, so the judges compare answers to the same question. In detector training the title of D4 was a source title, and only some of those were questions. The genre "blog post" was used for all three detectors.
- The 200 prompts come from the 541 that were reserved before training. No detector saw their source groups.
