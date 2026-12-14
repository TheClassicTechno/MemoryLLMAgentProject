# Pre-specification L2: does better retention change the answers?

Written 2026-12-14, before any code for this study existed or was run. Reported regardless of outcome. Changes go in dated amendments at the bottom, written before the results they affect are seen.

## Why
L1 measured evidence availability: whether the evidence turns survive retention and reach the top 5. On the LongMemEval test split at K = 50, matched access, the learned rule L1 got all evidence into the top 5 for 22.3% of questions, against 13.8% for user-recency and 2.1% for recency (`results/learned/learned_retention_test.json`). Availability is not accuracy. A reader can fail on evidence it was given, and it can sometimes answer without the evidence. This study asks whether the availability gain turns into correct answers.

## Use of the test split
The rules stay exactly as frozen in L1. Nothing is fitted, tuned or selected here. The test split is reused only to measure a second outcome (answer correctness) of the same frozen rules. The conditions, the reader, the judge and the comparisons are all fixed below, before any answer is generated.

## Population
- **Primary:** test_clean, the 92 questions in `results/learned/longmemeval_split.json`.
- **Secondary:** test_all (94).

## Conditions (K = 50; selection is dense top-5, as in L1)
- C1 recency
- C2 user-recency (the best simple rule by test dense recall in L1)
- C3 L1 learned rule (logistic regression, C = 0.1, refit exactly as in `learned_retention_test.py`; the refit must reproduce the L1 test strict retention before any reader call)
- C4 future oracle (privileged; it keeps the evidence, then dense top-5 selects from the buffer)
- C5 evidence only (privileged reader ceiling): the evidence turns themselves, at most 5, chosen by `oracle_select_multi` from the full history

## Reader (fixed)
- **Model:** `qwen3.5:9b` via Ollama, `think: false`, temperature 0, seed 0, `num_predict` 128, `num_ctx` 16384.
- **System message:** "Answer the question using only the conversation excerpts below. If they do not contain the answer, say that you do not know. Be brief."
- **User message:**
  - one line per excerpt, in stream order: "[<session date>] <role>: <content>", with no truncation;
  - then "Current date: <question_date>";
  - then "Question: <question>".
- The reply is used as given.
- Ollama's `prompt_eval_count` is recorded. A prompt that reaches `num_ctx` is counted and reported as truncated.

## Judge (fixed)
- **Primary:** the official LongMemEval judge.
  - Prompts: `get_anscheck_prompt` from `src/evaluation/evaluate_qa.py` in the LongMemEval repository, copied verbatim, with one prompt per question type.
  - Model: `gpt-4o-2024-08-06`, temperature 0, `max_tokens` 10.
  - A response is correct if "yes" appears in the lowercased reply, as in the official script.
- **Secondary:** the same prompts and settings with `qwen3.5:9b` (Ollama, `think: false`).
  - Agreement with the primary judge is reported overall and per condition.
  - The secondary judge is the same model as the reader, so it is only a check on the primary judge, never a replacement.

## Metrics
- Accuracy per condition: the share of questions judged correct.
- Paired differences C3 − C2 and C3 − C1, with a bootstrap over questions (2000 resamples, seed 20261214).
- Accuracy split by whether all evidence reached the top 5, per condition.
- Per question type (descriptive; the cells are small).

## Predictions (fixed now)
- P1: on test_clean, accuracy is ordered C5 ≥ C4 ≥ C3 > C2 ≥ C1.
- P2: C3 − C2 > 0 with a paired bootstrap 95% lower bound above 0. This test is underpowered: with 92 questions and a dense-recall gap of about 8.5 pp, it may fail even if the effect is real. A failure is reported as "not shown", not as "no effect".
- P3: the accuracy gain C3 − C2 is smaller than the dense-recall gain C3 − C2 on the same questions, because the reader sometimes fails on evidence it was given.
- P4: the two judges agree on at least 85% of all judged (question, condition) pairs.

## What would change the conclusion
- If C3 − C2 is about zero, or negative, while C5 is far above both, the availability gain does not reach the answers at this reader and scale. The paper then says that, and does not claim an end-to-end improvement.
- If C5 is low (below 50%), the reader is the bottleneck, and accuracy is a weak test of retention at this scale. The paper says so.

## Output
- `results/learned/answer_accuracy.json` and `results/learned/answer_accuracy_records.jsonl`, both opened with mode "x". The records hold every reader reply and every judge reply.
- Code: `neurips_experiments/learned_retention_answers.py`.
- The OpenAI key is read from the environment or the local `.env`. It is never printed or written to any file.
