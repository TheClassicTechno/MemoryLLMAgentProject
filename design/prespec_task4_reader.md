# Pre-specification: LLM reader on LoCoMo (Task 4)

Status: written before the paper's reader (`qwen3.5:9b`) was run on LoCoMo. No answer,
F1 or judge score exists for any LoCoMo question under that model. The only LoCoMo reader
calls so far are a one-conversation plumbing test with `qwen3.5:0.8b` (section 11),
whose outputs were deleted. The predictions (section 8) were committed before the
full run.

Code frozen at: branch `task4-llm-reader`, script
`neurips_experiments/locomo_reader_study.py`, in the commit that adds this file. Written
2026-12-16. The full `qwen3.5:9b` run happens on Juli's machine (24 GB), from the commit
that holds the predictions, with nothing changed (issue #4, 2026-12-09).

## 1. Question

RQ4 says recall predicts accuracy: when the required item reaches the reader, it answers;
when it does not, it cannot. The paper shows this on the synthetic task only (Table
`tab_llm`) and says that no language-model reader was run on LoCoMo. On LoCoMo the paper
measures only evidence recall: whether the evidence turn is among the k = 5 turns a
selector exposes.

1. When the evidence turn is in the exposed set E, how often does the reader answer
   correctly? When it is not, how often does it still answer correctly?
2. Do the paper's recall contrasts at K = 50 (mixed, access, query awareness) carry over
   to answer accuracy, with the same sign?

What is already known, from the committed `results/naacl/locomo_stream_results.json`
(evidence recall, 1,122 questions):

| Cell | Evidence recall | Questions with the evidence in E |
|---|---|---|
| recency retention K = 50, recency selection | 0.2% | 2 |
| recency retention K = 50, Jaccard selection | 4.5% | 50 |
| recency retention K = 50, dense selection | 7.1% | 80 |
| keep_all, dense selection | 51.2% | 574 |

Out of scope: retention or selection rules (unchanged), the compressed-memory
(observation) section, and the Task 2 judge audit. This study's own hand check (section
5) is new and separate; it uses none of the files in `results/naacl/judge_audit/`.

## 2. Conditions

Six conditions, each over all 1,122 questions (LoCoMo categories 1 to 4 with exactly one
evidence turn that resolves to a dialogue turn, the Section 5.1 filter). The four
retrieval cells are the ones above, rebuilt with `study.retain` and `study.select` exactly
as `locomo_stream_study.run_cell` builds them (seed 20261012, k = 5).

| Condition | What the reader sees | Synthetic counterpart in `tab_llm` |
|---|---|---|
| `no_memory` | `(no information available)` | no_memory |
| `evidence_only` | the evidence turn alone | oracle_fact |
| `recency50_recency` | the 5 most recent turns of the K = 50 recency buffer | bounded_recency |
| `recency50_jaccard` | the Jaccard top 5 of the K = 50 recency buffer | bounded_query |
| `recency50_dense` | the dense (all-mpnet-base-v2) top 5 of the K = 50 recency buffer | (none) |
| `keepall_dense` | the dense top 5 of the whole conversation | full_context, see deviation 3 |

Turns appear in the order the selector returns them, as the synthetic study passes facts.

6 x 1,122 = 6,732 reader calls.

## 3. Reader settings

Reused unchanged from `results/naacl/llm_answer_study_qwen3.5_9b.json` (`config`) and
`llm_answer_study_ollama.py`. A unit test checks that the request body is byte-identical.

| Setting | Value |
|---|---|
| Model | `qwen3.5:9b` in Ollama, digest `c97eb11d70b1` (Q4_K_M, 6.6 GB); a command-line argument, default this model |
| Endpoint | Ollama `/api/chat`, `stream: false` |
| System prompt | "Reply with only the answer: a single word or short phrase, no explanation." |
| User prompt | `Answer the question using only the context.\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:` |
| Empty context | `(no information available)` |
| Decoding | `think: false`, temperature 0, seed 20260829, `num_predict` 32 |
| Scored text | first non-empty line of the reply |
| `num_ctx` | not set (Ollama's default), as in the synthetic run; see the context check in section 7 |

### Deviations forced by LoCoMo

1. **Session dates on context lines.** Each turn the reader sees is written
   `[<session date_time>] <Speaker>: <text>`, for example
   `[1:56 pm on 8 May, 2023] Caroline: ...`, using the dataset's own `session_N_date_time`
   string. 280 of the 1,122 questions are temporal (category 2), and 278 gold answers are
   dates or time periods. A turn has no date of its own, so without the prefix those
   questions could not be answered even with the evidence present, and "accuracy given
   evidence present" would mix up retrieval and missing dates. **Selection still runs on
   the plain `Speaker: text`**, so E, and every recall number above, is unchanged. Gate 1
   (section 7) checks this.
2. **Context items are dialogue turns, k = 5.** Synthetic contexts were 3 one-sentence
   facts. LoCoMo turns are longer: up to 94 words with the date prefix, and the longest 5
   turns of all 5,882 total 447 words.
3. **No whole-conversation condition.** The synthetic `full_context` fed every fact (10
   per episode). A LoCoMo conversation is 369 to 689 turns, roughly 15 to 30 thousand
   tokens, which is not a cell the paper reports and would not fit Ollama's default
   context. The unbounded cell is `keepall_dense`, the paper's unbounded LoCoMo cell.
4. **Scoring.** Exact match is too strict for free-text answers. The reader is scored with
   LoCoMo's token-F1 and an LLM judge (section 5), as Task 4 asks.
5. **Answer length.** `num_predict` stays at 32. Gold answers have a median of 3 words,
   a 99th percentile of 16 and a maximum of 27; 13 exceed 15 words. Replies cut by the
   limit (`done_reason == "length"`) are counted per condition and reported; nothing is
   rescored.

## 4. Data and seeds

| | |
|---|---|
| Data | `data/locomo/locomo10.json` (snap-research/locomo, CC BY-NC 4.0), 10 conversations |
| Questions | 1,122: category 4 (single-hop) 795, category 2 (temporal) 280, category 3 (open-domain) 42, category 1 (multi-hop) 5; 5 dropped for a malformed evidence id |
| Gold answer | the `answer` field, as a string (4 answers are integers) |
| Selection seed | 20261012 (`locomo_stream_study.SEED`) |
| Reader seed | 20260829 (`study.SEED`, as in the synthetic Ollama run) |
| Dense model | `sentence-transformers/all-mpnet-base-v2`, encoded exactly as `locomo_stream_study.main` does (same texts, sorted, batch 64) |

Gold answers are lined up with questions by repeating `build()`'s filter in qa order and
checking that the two question lists are identical. Question text is not a usable key:
conversation 7 repeats question texts, and conversation 1 has a category-4 and a
category-5 question with the same text.

LoCoMo is not a fresh test set: its retrieval cells were inspected while the paper was
written. The reader numbers are new measurements on those cells.

## 5. Scoring

**Token-F1 (primary for comparability with LoCoMo).** A port of `eval_question_answering`
in `task_eval/evaluation.py`, snap-research/locomo commit
`3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376`:
- normalization: drop commas, lowercase, strip punctuation, remove "a", "an", "the" and
  "and", collapse whitespace;
- Porter stemming (`nltk` 3.9.2);
- categories 2, 3 and 4: F1 of token multisets; for category 3 the gold answer is cut
  at the first ";";
- category 1: gold and reply are split on commas, and the score is the mean over gold
  parts of the best F1 against any reply part.

**LLM judge (primary for correctness).** gemini-2.5-flash-lite, temperature 0, JSON
output, through the project's existing Gemini caller (`locomo_provenance_validation.call`).
The judge sees only the question, the gold answer and the reply. It does not see the
condition, the context or the evidence. Each distinct (question, gold, reply) triple is
judged once, and the label is reused wherever that triple occurs. An empty reply is
WRONG without a judge call. The prompt (`JUDGE_PROMPT` in the script) asks for CORRECT or
WRONG under these rules:
- paraphrases, different wording and different date formats count as CORRECT;
- extra detail is fine if it does not contradict the gold answer;
- if the gold answer lists several items, the reply must give at least half of them;
- "not available", a refusal or an answer to a different question is WRONG;
- a relative time ("last week") is WRONG when the gold answer is a date or a time period;
- no outside knowledge about the people.

The rubric is stricter than the "be generous" judges used in some LoCoMo evaluations; it
is fixed here and not tuned after seeing labels.

**Abstention rate (descriptive).** The fraction of replies containing "no information
available" or "not mentioned", LoCoMo's own test for a no-answer reply.

**Hand check of the judge (about 50 decisions).** The `sheet` step samples distinct
judged triples from the full run, stratified by judge label x F1 band (F1 >= 0.5 or
< 0.5): 13 judge-CORRECT with high F1, 13 judge-WRONG with low F1, and 12 in each of the
two cells where the judge and F1 disagree. Seed 20261012, items shuffled. The sheet shows
question, gold answer and reply, without the judge's label. Nick labels it CORRECT or
WRONG under the judge's rubric, without opening `key.json`. Reported: raw agreement,
agreement per stratum, and agreement weighted by stratum size, which estimates agreement
over all judged triples.

## 6. Statistics

**Per condition:**
- evidence recall;
- mean F1 and judge accuracy, overall, given evidence present, and given evidence absent
  (the `tab_llm` layout);
- by category, and for **temporal questions (category 2) separately from the rest**, with
  the same overall / present / absent split;
- abstention rate, number of truncated replies, and the longest prompt in tokens.

**Contrasts on F1, judge accuracy and evidence recall.** Paired, same questions, at K = 50:

| Contrast | a minus b |
|---|---|
| mixed | `keepall_dense` minus `recency50_recency` |
| access | `keepall_dense` minus `recency50_dense` |
| query awareness at matched access | `recency50_dense` minus `recency50_recency` |
| dense vs. Jaccard at matched access | `recency50_dense` minus `recency50_jaccard` |

**Bootstrap unit: the conversation (10).** All questions of a conversation share one
stream and one buffer. Percentile bootstrap over conversations, 2,000 resamples, seed 1
for single-condition intervals and seed 2 for paired contrasts, as in
`locomo_stream_study.py`. Conditional means pool the present (or absent) questions of the
resampled conversations.

Things to keep in mind when reading the results:
- The "evidence present" groups in the bounded cells are small: 2, 50 and 80 questions,
  concentrated in a few conversations. Their intervals will be wide, and
  `recency50_recency` given present (2 questions) will not be interpreted.
- With 10 conversations, every interval is coarse.
- "Evidence absent" accuracy above zero is possible. Another turn may repeat the
  answer, the question may give it away, or the reader may guess; category 3 questions
  invite inference. This is what the absent column measures, not a bug.
- Ollama at temperature 0 with a fixed seed has been deterministic on one machine (gate
  3). This study does not claim it is deterministic across machines or Ollama versions;
  the version is recorded.

**No best-of claims.** One reader, six conditions, four contrasts on three metrics; all
are reported in full. The headline is the present-vs-absent split in `keepall_dense` and
`evidence_only`, and the sign of the four contrasts on judge accuracy.

## 7. Gates before any answer is read

The `read` step runs these in order and stops at the first failure. Nothing is
interpreted after a failure, and Nick is told.

1. **Retrieval reproduction (always, on all 10 conversations).** For each of the four
   retrieval cells:
   - every exposed set has exactly 5 turns;
   - per-question evidence recall equals `locomo_stream_study.run_cell`'s;
   - pooled recall equals the value in `results/naacl/locomo_stream_results.json`, by
     exact float equality.
   
   `evidence_only` must contain the evidence turn for every question.
2. **Reader identity (`qwen3.5:9b` only).** The local model's digest starts with
   `c97eb11d70b1`.
3. **Reader reproduction (`qwen3.5:9b` only).** The synthetic `bounded_query` condition
   (300 prompts, rebuilt from the seed) must give every prediction saved in
   `results/naacl/llm_answer_records_qwen3.5_9b.jsonl`, and accuracy 149/300 = 0.4967.

Then, a **context check**. The longest LoCoMo prompt is sent once, and its token count
(`prompt_eval_count` plus any cached tokens) must be at most 1,952, the smallest Ollama
default context (2,048) minus 32 for the reply and a margin of 64. Every later call is
checked the same way. Ollama truncates an over-long prompt without an error.

For any other model, gates 2 and 3 are skipped, and the run is marked `plumbing_only`.
A `--conversations` subset is also marked `plumbing_only`. Such runs are tests of the
code, not results.

Known risks:
- Gate 1 re-encodes 9,542 texts on the machine that runs it, and the committed numbers
  came from another machine. On Nick's laptop (2026-12-16, plumbing run) gate 1 passed:
  all four recalls equal the committed values exactly.
- Gate 3 depends on the Ollama build reproducing the saved replies.
- Ollama 0.40.22 pulled `qwen3.5:0.8b` as an MLX build (mxfp8, MLX runner), not GGUF. A
  fresh `ollama pull qwen3.5:9b` on a new Ollama may likewise give a different build from
  the paper's Q4_K_M `c97eb11d70b1`. The full run should use the copy already on Juli's
  machine; gate 2 stops the run if the digest differs.

If any gate fails on Juli's machine, the run stops, and the next step is decided with
Nick and Juli, not in the script.

## 8. Prediction

Committed 2026-12-18, before any `qwen3.5:9b` call on LoCoMo, in
`neurips_experiments/PREDICTIONS_2026-12.md`, section "Task 4: LLM reader on LoCoMo".
Three predictions, all on judge accuracy (none on token-F1): accuracy when the evidence
turn is in E, accuracy when it is not, and the ordering of conditions by recall. Anything
decided after seeing results is labelled post hoc.

## 9. Outputs

All in `results/naacl/`; `<model>` is the model name with `:` and `/` replaced by `_`.
JSON files are opened with mode `"x"` and never overwritten.

| File | Contents |
|---|---|
| `locomo_reader_run_<model>.json` | config, Ollama version, model digest, gate results |
| `locomo_reader_records_<model>.jsonl` | one line per reader call: condition, conversation, question, gold, category, exposed dia_ids, evidence present, reply, `done_reason`, prompt tokens. Appended to only by `read --resume`, which first checks that the config matches |
| `locomo_reader_judge_<model>.jsonl` | judge cache, one line per distinct triple; append-only |
| `locomo_reader_<model>.json` | summary (section 6) |
| `locomo_reader_check_<model>/` | `sheet.csv` (to label), `key.json` (judge labels; do not open before labelling), `annotated.csv` (the labelled copy), `agreement.json` (section 5) |

Commands, from the repo root:

    python neurips_experiments/locomo_reader_study.py read     # gates, then 6,732 calls
    python neurips_experiments/locomo_reader_study.py judge    # needs GEMINI_API_KEY
    python neurips_experiments/locomo_reader_study.py report   # summary
    python neurips_experiments/locomo_reader_study.py sheet    # 50-item hand-check sheet
    python neurips_experiments/locomo_reader_study.py agreement  # after annotated.csv exists

The paper's Limitations sentence ("No language-model reader was run on LoCoMo") lives in
`main.tex`, which is Juli's lane. A replacement sentence is proposed in the PR, not
edited here.

## 10. Time

These are estimates for `qwen3.5:9b`. No `qwen3.5:9b` call has been made on LoCoMo. The
only LoCoMo reader calls so far are the plumbing run in section 11, with a different
model; its outputs were deleted and no number from it is used. The synthetic
Qwen run took 107 to 129 s per 300 calls (about 0.4 s a call) with 3-fact prompts. LoCoMo
prompts are longer: at most about 450 words of context.

| Step | Estimate | Where |
|---|---|---|
| gate 1: encode 9,542 texts, rebuild 4 cells | about 1 to 2 minutes | any machine with the venv |
| gate 3: 300 synthetic calls | about 2 minutes | Juli's machine |
| `read`: 6,732 calls | about 1 to 3 hours | Juli's machine |
| `judge`: at most 6,732 distinct triples, 8 parallel calls | about 10 to 30 minutes | needs `GEMINI_API_KEY` |
| `report`, `sheet`, `agreement` | seconds | anywhere |

Qwen3.5-9B (6.6 GB) does not fit comfortably next to the OS on Nick's 8 GB laptop, so the
script is tested end to end there on one conversation with a smaller Qwen model. That run
is marked `plumbing_only`, written outside `results/` and not committed.

## 11. Plumbing run (code check only, not a result)

2026-12-16, Nick's laptop (Apple M3, 8 GB), Ollama 0.40.22, `qwen3.5:0.8b` (digest
`d9c89605f39a`, MLX mxfp8), conversation 0 only (112 questions x 6 conditions = 672
calls), written to a scratch directory outside the repo and deleted afterwards. No
`GEMINI_API_KEY` was set, so `judge` was not run, and `sheet` correctly refused to run
without judge labels.

- Gate 1 passed on all 10 conversations (exact match). Gates 2 and 3 were skipped, as
  designed for a model other than `qwen3.5:9b`.
- Context check: longest prompt 439 tokens; maximum over all 672 calls 550.
- All 672 replies stopped on their own (`done_reason` "stop"). None was empty, none had a
  thinking block, and none had more than one non-empty line.
- About 0.33 to 0.46 s per call, 7 minutes in all, including about 1 minute of encoding.
- `report` crashed on a paired contrast with no judged questions. Fixed before this commit:
  an empty contrast is recorded as null, and `report` refuses to write a non-plumbing
  summary while any reply lacks a judge label, because the summary cannot be overwritten.
