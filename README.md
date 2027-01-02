# What Should an Agent Remember? Disentangling Retention from Retrieval in Bounded-Memory Evaluation

## Current manuscripts

[Scorer and event-log checks](jan02/preflight_counts.json) cover the private reference files. The full date study awaits independent author verification. These counts describe input validation only.

**January 2 update.** Both drafts include the [paired reader analysis](jan02/README.md). Of the 5.67 token F1 points that dense retrieval gained over recency, 1.31 came from questions where the annotated turn was outside the shared store. The gain over rank fusion was 0.20 points with a paired 95% interval of −0.65 to 1.06. These exploratory comparisons measure answer overlap. Independent human adjudication and the full 118-question date study remain pending.

Run `python jan02/check.py` with NumPy to verify the [aggregate comparisons](jan02/results.json). See the [analysis plan](jan02/plan.txt), [date protocol through Amendment 6](design/prespec_longmemeval_dates.md) and [selected-results archive](review_dec27/anonymous-reproduction.zip).

[Storage and display sweep](chronology_dec21/BUDGET.md) · [Figure 4](NAACL/submission/fig_budget.pdf) · [Aggregate results](chronology_dec21/budget.json)

At a 50-turn storage cap, doubling the display from five to ten turns gave dense retrieval six more complete evidence sets. At 400 turns it added 42. The relative benefit of expanding storage or display depended on the selector and which histories we kept. See the KDD draft on pages 6 and 17–18 or the ACL draft on pages 7 and 23.

See the [December 27 review](review_dec27/README.md) for the updated timestamp analysis, overlap diagnostics and open checks. The [chronological reader study](review_dec27/paired_protocol.md) has [automatic results](review_dec27/reader_results.json) and a [selected-results reproduction archive](review_dec27/anonymous-reproduction.zip).

| Review layout | Paper | Standalone LaTeX |
|---|---|---|
| KDD 2027 Datasets and Benchmarks | [Named PDF](KDD2027/main.pdf) | [Source ZIP](KDD2027/source.zip) |
| ACL | [Anonymous PDF](ACL2027/main.pdf) | [Source ZIP](ACL2027/source.zip) |

For a quick read, start with page 1 of the KDD draft, then pages 5–6 for results and limitations. Page 14 gives the reader comparison. See the [December 28 verification report](review_dec27/editorial/final_checks.md) for checks and outstanding work.

Both drafts use the [shared manuscript](NAACL/submission/main.tex). The [earlier preprint](https://arxiv.org/abs/2610.00366) predates these revisions. The [audit](review_dec25/AUDIT.md) explains the changes, public checks and remaining validation. See the [claim-to-source map](review_dec25/CITATIONS.md) for all 46 references.

**How much does retrieval help when two agents remember the same history?** After excluding sessions dated after each question, dense retrieval beat recency by 31.9 percentage points in complete evidence recall across 470 LongMemEval-S questions with full access. With both methods limited to the latest 50 turns, the gap fell to 4.0 points. The earlier 33.2-point comparison used the supplied histories before filtering.

[Stored LongMemEval results](results/extensions/longmemeval_stream_results.json) · [Run the studies](#running-each-study) · [Rebuild tables](#tables)

![Required-fact recall by memory budget, by delay, and the access/selection decomposition](results/neurips/fig_main.png)

## The problem

An LLM agent that runs for a long time sees more text than it can keep, so it makes two
different decisions:

- **Retention:** when something new arrives, what do I keep in my limited memory? This
  happens *before* any question is asked, so it cannot use the question.
- **Selection** (retrieval): when a question arrives, which stored items do I show the
  model? This *can* use the question.

Memory benchmarks usually report one end-to-end number, which cannot say which decision
helped or hurt, and which can hide an unfair comparison (one method searching the whole
history while another only sees a small buffer). This repo separates the two decisions,
crosses them in a grid (5 retention rules × 5 selection rules), and scores **every cell on
the same 300 seeded episodes**. Because what you show the reader is a subset of what you
kept,

    required-fact recall  <=  retention rate

holds for every query and every selector. The tests in `tests/` check this and the other
invariants of the harness.

## Headline results

| Result | Number | Where |
| :--- | :--- | :--- |
| Query-aware selection gain with access held fixed | **+15.5 pp** recall (95% CI [+12.8, +18.2]) | synthetic grid |
| Same gain measured as a mixed comparison (as an earlier version of this benchmark did) | +68.7 pp, of which +53.2 pp is access | synthetic grid |
| Recall vs. retention under bounded memory | exactly equal for query-aware, dense and oracle selection; every recency-agent failure is an eviction | synthetic grid |
| Ceiling on real text | holds in all 25 SQuAD cells and all 80 LoCoMo cells | SQuAD, LoCoMo |
| Information kept by LoCoMo's extracted-fact memory | 74–82% of what is needed | LoCoMo |
| Same decomposition on LongMemEval (470 questions, store of 50 turns) | full-history retriever vs. recency: **+33.2 pp**; at matched access: **+4.0 pp** [+2.3, +6.0] | LongMemEval |
| Headroom in retention, not retrieval | a rule that knows the future questions retains evidence for **+53.4 pp** more questions than the best query-blind rule | LoCoMo |
| Retrieval on dialogue is not saturated | a cross-encoder reranking the dense top 20 (pre-specified) gains **+12.9 pp** [+9.8, +16.0] with every turn kept, but the evidence is outside the top 20 for 29.3% of questions | LoCoMo |

The paper's numbers are each traced to a result file and JSON key in
`NAACL/claim_evidence_map_naacl.md` (original claims: `NEURIPS/claim_evidence_map.md`).
Research-integrity rules are in `NEURIPS/CLAUDE.md` and `NEURIPS/checklist.md`.

> **Old code.** This repo started as a learned-memory-policy agent (Dec 2025). Auditing it showed
> that its evaluation measured access rather than memory: the strongest methods re-ranked the full
> history while the weakest saw a buffer, a template bug blanked the queried attribute, distractors
> carried a detectable prefix, and episodes were unseeded. That code now lives in
> [`legacy/`](legacy/README.md). Do not cite anything from it.

## Recent updates (Dec 2026)

- **LongMemEval replication:** the retention × selection grid on 470 LongMemEval-S questions. The
  ceiling holds in all 100 cells, and all pre-registered predictions held.
- **Future-oracle headroom:** an upper bound for retention that knows the future questions.
- **New selection rules** (BM25, cross-encoder reranking; predictions pre-registered in
  `design/prespec_task3_selection.md`): they narrow but do not close the gap on LoCoMo, and do
  not consistently narrow the synthetic gaps. Some predictions failed, and the paper reports them
  as failed.
- **Derived memories:** released LoCoMo session summaries and a per-session notes summarizer, compared
  with raw turns at a matched budget (Studies D and E).

The paper's abstract now leads with the LongMemEval result. Numbers above are from
`NAACL/submission/main.tex` and the result files it cites.

## Layout

| Path | What it is |
|---|---|
| `neurips_experiments/study.py` | The synthetic harness: `retain()`, `select()`, `run_cell()`, bootstrap. Every other study imports from it. |
| `neurips_experiments/squad_stream_study.py` | Same grid on real text (SQuAD). |
| `neurips_experiments/locomo_stream_study.py` | Same grid on LoCoMo long dialogues. |
| `neurips_experiments/locomo_provenance_*.py` | How much of the needed information survives in LoCoMo's extracted observations (citation rule, Gemini judge, matched budget). |
| `neurips_experiments/locomo_judge_audit*.py`, `locomo_per_conversation.py` | Audit of the judge and per-conversation sensitivity. |
| `neurips_experiments/llm_answer_study*.py` | Puts an LLM reader (FLAN-T5, or Qwen via Ollama) at the end of the pipeline. |
| `neurips_experiments/make_tables.py`, `make_naacl_llm_table.py`, `figures.py` | Build the paper's tables and figure from the result JSONs. |
| `results/neurips/`, `results/naacl/` | Outputs. Result JSONs are committed. |
| `NAACL/submission/tables/` | Generated LaTeX tables. Never hand-edit; regenerate them. |
| `tests/test_invariants.py` | Checks on the harness (see below). |
| `legacy/` | Invalid original code, kept for history. |

## Setup

Python 3.9 was used for all committed results.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # pinned versions
```

### Datasets (not in the repo)

`data/` is gitignored. Download the files to exactly these paths:

| Dataset | Path | Source |
|---|---|---|
| SQuAD v1.1 dev | `data/squad_dev-v1.1.json` | https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json |
| LoCoMo (10 conversations) | `data/locomo/locomo10.json` | `data/locomo10.json` in https://github.com/snap-research/locomo (CC BY-NC 4.0) |
| LongMemEval-S (cleaned) | `data/longmemeval/longmemeval_s_cleaned.json` (SHA-256 checked at load) | https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned (MIT) |

### API key and local model

- `locomo_provenance_validation.py` calls the Gemini API. Set your own key in the
  environment: `export GEMINI_API_KEY=...`. Never commit keys or `.env` files.
- `llm_answer_study_ollama.py` needs [Ollama](https://ollama.com) running locally with
  `ollama pull qwen3.5:9b`.

## Running each study

Run everything from the repo root. Each command lists where its output goes.

| Study | Command | Writes |
|---|---|---|
| Synthetic grid (main harness) | `python neurips_experiments/study.py` | `results/neurips/study_results_task3.json`, `per_question_records_task3.jsonl` |
| Task 3 grids (`bm25`, `dense_rerank`) | `python neurips_experiments/study.py`, `python neurips_experiments/squad_stream_study.py`, `python neurips_experiments/locomo_stream_study.py` | `results/neurips/study_results_task3.json`, `per_question_records_task3.jsonl`, `squad_stream_results_task3.json`, `results/naacl/locomo_stream_results_task3.json` |
| Dense-embedding cache (only if rebuilding) | `python neurips_experiments/embed_cache.py` | `results/neurips/embeddings.npz`, `embeddings_meta.json` |
| SQuAD replication | `python neurips_experiments/squad_stream_study.py` | `results/neurips/squad_stream_results_task3.json` |
| LoCoMo grid | `python neurips_experiments/locomo_stream_study.py` | `results/naacl/locomo_stream_results_task3.json` |
| LoCoMo provenance (Gemini judge) | `python neurips_experiments/locomo_provenance_validation.py` | `results/naacl/locomo_provenance_validation.json`, `locomo_provenance_raw.jsonl` |
| LoCoMo matched-budget re-score | `python neurips_experiments/locomo_provenance_budget.py` | `results/naacl/locomo_provenance_budget.json` |
| Task 2 human audit: freeze labels (once, before unblinding) | `python neurips_experiments/human_audit_freeze.py SHEET_A.csv SHEET_B.csv results/naacl/human_audit` | `results/naacl/human_audit/labels_annotator_{A,B}.csv` (label-only; no dataset text) |
| Task 2 human audit: score | `python neurips_experiments/locomo_human_audit.py` | `results/naacl/locomo_human_audit.json` |
| LoCoMo per-conversation sensitivity | `python neurips_experiments/locomo_per_conversation.py` | `results/naacl/locomo_per_conversation.json` |
| Order-dependence of the decomposition | `python neurips_experiments/decomposition_orders.py` | `results/naacl/decomposition_orders.json` |
| LLM reader, FLAN-T5 | `python neurips_experiments/llm_answer_study.py` | `results/neurips/llm_answer_study.json`, `llm_answer_records.jsonl` |
| LLM reader, Qwen (Ollama) | `python neurips_experiments/llm_answer_study_ollama.py` | `results/naacl/llm_answer_study_qwen3.5_9b.json`, `llm_answer_records_qwen3.5_9b.jsonl` |
| LongMemEval grid | `python neurips_experiments/longmemeval_stream_study.py` | `results/extensions/longmemeval_stream_results.json` |
| Future-oracle headroom | `python neurips_experiments/future_oracle_study.py` | `results/extensions/future_oracle_results.json` |
| Released LoCoMo summaries (Study D) | `python neurips_experiments/locomo_released_summary_study.py` | `results/extensions/locomo_released_summary_results.json` |
| Notes summarizer (Study E; see the script's docstring for its modes) | `python neurips_experiments/locomo_notes_study.py` | `results/extensions/locomo_notes_results.json` |
| Failure analysis | `python neurips_experiments/error_analysis.py` | `results/error_cases.json` |
| Main figure | `python neurips_experiments/figures.py` | `results/neurips/fig_main.pdf` |

Notes:

- `study.py`, `squad_stream_study.py` and `locomo_stream_study.py` write the `*_task3`
  files and refuse to overwrite them. The original result files stay committed and are not
  rewritten. To rerun one of these scripts, move its `*_task3` output aside first and compare.
- `locomo_per_conversation.py` also refuses to overwrite an existing output file, and
  `locomo_provenance_validation.py` resumes from its existing raw file. To rerun one from
  scratch, move the old output aside first and compare.
- `locomo_judge_audit.py` has two modes (`make`, `score`). The audit items and labels in
  `results/naacl/judge_audit/` are a blinded evaluation; do not open `key.json`,
  `annotations.json` or `results/naacl/locomo_judge_audit.json` if you are producing
  independent labels.
- `human_audit_freeze.py` and `locomo_human_audit.py` refuse to overwrite their outputs. The
  completed annotation sheets hold dataset text and are not in the repo; only the frozen
  label-only copies are.

## Tests

```bash
python -m unittest discover -s tests -v
```

Standard library only (pytest also works if installed). `tests/test_invariants.py` checks,
on the synthetic harness, that (a) recall never exceeds the retention rate in any cell,
(b) every cell is scored on identical episode IDs, (c) the oracle selector equals the
retention rate, and (d) the fixed seed reproduces the headline numbers (46.8% recall for
recency retention + query selection at K=5, and +15.5 pp for query awareness at matched
access). Each check runs on cells recomputed from the seed and on the committed
`results/neurips/per_question_records.jsonl`.

## Tables

```bash
make tables         # regenerate the generated tables from the result JSONs
make check-tables   # check the hand-laid NAACL tables against the result JSONs
```

- `make tables` rewrites `NAACL/submission/tables/tab_llm.tex` (reproduced byte for byte) and
  writes the one-column tables `NEURIPS/tab_*.tex` (git-ignored).
- The **other nine NAACL tables** (`tab_matrix`, `tab_uninformative`, `tab_budget`,
  `tab_delay`, `tab_density`, `tab_marking`, `tab_squad`, `tab_lme`, `tab_locomo`) are **laid out by hand** for the
  two-column ACL format; no script generates them. `make check-tables` parses every number in
  them (and in their captions) and checks it against the result JSONs at the printed
  precision. It only reports; it never edits a table. If you change a result JSON, rerun it.

## Where results go

- Raw experiment outputs: `results/neurips/` (synthetic, SQuAD, FLAN-T5) and
  `results/naacl/` (LoCoMo, Qwen reader, audits, decomposition).
- Paper tables: `NAACL/submission/tables/*.tex`, generated from those JSONs.
- Paper figure: `results/neurips/fig_main.pdf`, copied to `NAACL/submission/fig_main.pdf`.
- New claims: add a row to `NAACL/claim_evidence_map_naacl.md` naming the result file and
  JSON key.

## Citation

```bibtex
@misc{huang2026retention,
  title  = {What Should an Agent Remember? Disentangling Retention from Retrieval in Bounded-Memory Evaluation},
  author = {Huang, Juli},
  year   = {2026},
  note   = {Code: https://github.com/TheClassicTechno/MemoryLLMAgentProject}
}
```
