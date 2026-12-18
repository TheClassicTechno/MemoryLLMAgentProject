# Claim–evidence addendum for the NAACL version

Rows 1–32 of `NEURIPS/claim_evidence_map.md` carry over unchanged (every table value was copied
mechanically and re-verified: 207/207 identical). This file covers only what is new or corrected.

## New claims
| # | Claim in paper | Value | Source | Verified |
|---|---|---|---|---|
| N1 | Qwen3.5-9B answer accuracy by condition | 0.0 / 33.3 / 49.7 / 100.0 / 84.0 | `results/naacl/llm_answer_study_qwen3.5_9b.json` `conditions.*.answer_accuracy` | yes |
| N2 | Qwen acc given fact present | 98.9 / 98.6 / 100.0 / 84.0 | same, `acc_given_fact_present` | yes |
| N3 | FLAN acc\|present over bounded+full conditions | 70.7–73.7 | `results/neurips/llm_answer_study.json` | yes |
| N4 | Readers saw identical contexts (same recall per condition) | assert | `make_naacl_llm_table.py` assertion | yes |
| N5 | Absent-but-correct: 9 (Qwen) / 5 (FLAN), all because the gold value appears in another retained fact | 9/9, 5/5 | recomputed from `llm_answer_records_*.jsonl` + episode regeneration at seed 20260829 | yes |
| N6 | All 48 Qwen single-fact errors are event facts and formatting failures: 34 restate the fact, 14 return only the subject, 0 name a wrong value | 48/48 event; 34/14/0 | `llm_answer_records_qwen3.5_9b.jsonl`, `oracle_fact`, gold ∈ `VALUE_POOLS['event']` | yes |
| N7 | Post-hoc contains-gold scoring: Qwen single-fact 95.3; bounded Qwen cells move ≤0.7 pp (33.3→34.0, 49.7→50.0) | 95.3 / 0.7 | same records; **labelled post hoc in the paper** | yes |
| N8 | Bounded agent (query sel.) failures: FLAN 153 absent-wrong + 38 present-wrong = 191; Qwen 149 + 2 = 151 | counts | `make_naacl_llm_table.py` `failure_split` output | yes |
| N9 | SQuAD access effect on dense +44.3 [+38.3,+50.3]; query awareness at matched access +20.3 [+15.7,+25.0] | | `squad_stream_results.json` `contrasts.access_effect_on_dense`, `.jaccard_vs_recency_given_recency_buffer` | yes |
| N10 | Ceiling check covers 50 cells (both query types), 0 violations | | `study_results.json` `ceiling_check` | yes |
| N11 | Paired contrasts resample shared episodes jointly | | `study.py:426 paired_bootstrap_diff` | yes |

Qwen run provenance: `neurips_experiments/llm_answer_study_ollama.py qwen3.5:9b`, Ollama `/api/chat`,
9.7B params, Q4_K_M, temperature 0, seed 20260829, think=false, num_predict=32, first non-empty line
scored. System prompt and line rule fixed before any result was inspected (smoke test of 3 prompts only).

## Correction to the NeurIPS/arXiv text
The arXiv/PALM paper wrote: "The bounded agent's 63.7% failure rate splits into 52.7 pp where the fact
never arrived and 12.7 pp where it arrived and the model erred anyway: five in six failures are memory
failures." 52.7 + 12.7 = 65.4 ≠ 63.7, because 52.7 pp (158/300) includes 5 absent-but-correct queries.
Correct: 153/300 = 51.0 pp + 38/300 = 12.7 pp = 63.7 pp; 153/191 = 80% ("four in five"). The NAACL
text reports the counts (153 of 191) directly. **The arXiv version still contains the wrong
sentence; consider an arXiv v2.**


## LoCoMo (NAACL revision 2026-10-12, Section 5.1, Table 4)
Source: `results/naacl/locomo_stream_results.json`, produced by `neurips_experiments/locomo_stream_study.py` (seed 20261012; data `data/locomo/locomo10.json`, sha256 79fa87e9…98ff4). Predictions and the K=50 headline budget were written before the run in `idss-backend/NAACL/cross_paper_plan.md` (E2/E3).

| # | Claim | Value | JSON field |
|---|---|---|---|
| L1 | 10 conversations, 369–689 turns, 1,122 questions, 5 dropped | as stated | `config.turns_per_conversation`, `n_questions`, `n_dropped_malformed_evidence` |
| L2 | Ceiling holds in all 80 cells | 0 violations | `ceiling_check` |
| L3 | K=50 mixed +51.0 [+46.3,+56.3]; access +44.0 [+39.4,+49.3]; query +7.0 [+5.5,+8.4] | | `contrasts.50.*` |
| L4 | K=200 access +27.8, query +23.2 | | `contrasts.200.*` |
| L5 | Table 4 raw retention / dense recall per K | 4.0/2.9, 9.0/7.1, 18.4/12.8, 35.7/23.4 | `grid.K.recency.{oracle.retention, dense.recall}` |
| L6 | Unbounded dense 51.2 [46.4,56.4]; dense − lexical +26.6 [+20.9,+32.5] | | `grid.*.keep_all.dense`, `contrasts.*.dense_vs_jaccard_keep_all` |
| L7 | K=50 dense 1.9 pp below oracle [1.2,2.6] | −1.9 [−2.6,−1.2] | `contrasts.50.dense_vs_oracle_recency` |
| L8 | Observations cite 81.7% [79.3,84.4] of evidence turns ("loses 18%") | 0.817 | `compressed.keep_all_evidence_coverage` |
| L9 | Matched-token observation retention 26.1 vs raw 9.0 at K=50; dense +15.3 [+12.3,+18.4] | | `compressed.50.oracle.retention`, `compressed.50.obs_minus_raw_dense` |
| L10 | Table 4 observation rows; unbounded obs dense 61.1 | | `compressed.K.{oracle.retention,dense.recall}`, `compressed.keep_all_dense` |
| L11 | Reverse order and Shapley (synthetic, Section 4): query awareness takes all +68.7 in the reverse order; Shapley +26.6 access, +42.1 query; recency recall 31.3 with or without full history | 68.7 / 0.0; 26.6 / 42.1; 31.3 | `results/naacl/decomposition_orders.json` → `synthetic_informative.{order2_query,order2_access,shapley_access,shapley_query,cells}` (rows added 2026-12-08; values checked against the JSON) |
| L12 | LoCoMo K=50: reverse-order access 0; Shapley +22.0 access, +29.0 query | 0.0; 22.0 / 29.0 | `results/naacl/decomposition_orders.json` → `locomo_K50.{order2_access,shapley_access,shapley_query}` |


## LoCoMo provenance validation (round 2, Section 5.1)
Sources:
- `results/naacl/locomo_provenance_validation.json` (`neurips_experiments/locomo_provenance_validation.py`)
- `results/naacl/locomo_provenance_budget.json` (`neurips_experiments/locomo_provenance_budget.py`)

Judge: gemini-2.5-flash-lite, temperature 0, blinded to citation; 1,121 of 1,122 judged (1 failed call).

| # | Claim | Value | JSON field |
|---|---|---|---|
| P1 | Judge-based coverage 74.3% [69.9, 77.7] | 0.743 | `coverage.judge_answer_conveyed_by_session_obs` |
| P2 | Judge credits a citing observation for 75.4% [70.8, 79.4] of cited questions | 0.754 | `cited_group.judge_selects_a_citing_obs` |
| P3 | Answer found in a non-citing observation for 50.7% [44.9, 56.3] of uncited questions (predicted < 30%; weakening criterion met) | 0.507 | `uncited_group.judge_selects_any_obs` |
| P4 | Judge-rule matched-budget retention at K=50: 23.9 [20.1, 27.9]; 78 observations vs. 50 turns | | `by_k.50.obs_retention_judge`, `mean_items_obs` |
| P5 | Abstract "74–82% of needed information" | judge 74.3 / citation 81.7 | P1 and L8 |
| P6 | Misses are mostly date questions lacking an absolute date | inspection of `examples_cited_but_not_judged` | qualitative |

## Round 3 (2026-10-12, third review)
P5 is **superseded**. The abstract no longer says "74–82% of needed information".

| ID | Claim in paper | Value | Source (results/naacl/…) |
|---|---|---|---|
| R1 | 1,121 judged: one malformed judge response (conversation 4, qi 54); counting it either way gives 74.2 / 74.3% | 0.7424 / 0.7433 | `locomo_judge_audit.json` → `excluded_question` |
| R2 | Audit agreement with the judge 76.9% [63.3, 89.9]; with citation 58.1% [44.3, 71.1] | | `locomo_judge_audit.json` → `weighted` |
| R3 | Judge precision 0.70, recall 0.98; citation precision 0.57 | | `weighted.judge_precision`, `judge_recall`, `citation_precision` |
| R4 | Audited coverage 52.9% [39.4, 65.6]; 64.0% if partial answers count (abstract: 53%, CI 39–66%) | | `weighted.coverage_annotator`, `sensitivity` |
| R5 | Non-temporal questions: 61% audited vs. 85% judge (**post hoc**) | 0.613 / 0.847 | `locomo_judge_audit.json` → `post_hoc_by_temporal` (category 2 = temporal; added after scoring) |
| R6 | The obs > raw ordering would reverse only below 35% credited-observation precision | 9.0 / 26.1 = 0.345 | arithmetic on Table 4 |
| R7 | Access > query in 10/10 conversations and 10/10 LOCO folds; access 42.3–45.2, query 6.5–7.4 pp | | `locomo_per_conversation.json` → `summary` |
| R8 | Obs > raw at matched budget in 10/10 conversations | | `summary.n_conversations_obs_gt_raw` |
| R9 | Per-conversation table (appendix) | | `locomo_per_conversation.json` → `per_conversation` (regression check passed) |

Annotator: Claude Opus 5.5. These are model labels, not human labels. The annotator was blinded per item, but it knew the hypotheses.
Predictions, before scoring:

| Prediction | Result |
|---|---|
| Agreement strata ≥ 80% | Failed for cited & judge-yes (70%); held for uncited & judge-no (100%) |
| Disagreement strata ≥ 50% agree with the judge | Held: 95% and 70% |
| Coverage within ±8 pp of 74.3% | **Failed** |
| Kill (weighted agreement < 70%) | Not met (76.9%), but the CI includes values below 70% |

## Round 4 (2026-12-08 rewrite)
Predictions: `neurips_experiments/PREDICTIONS_2026-12.md` (Studies A, B), committed in 1dbcacc before any run.
Sources: `results/extensions/longmemeval_stream_results.json` (`neurips_experiments/longmemeval_stream_study.py`),
`results/extensions/future_oracle_results.json` (`neurips_experiments/future_oracle_study.py`).

| ID | Claim in paper | Value | Source / field |
|---|---|---|---|
| M1 | LongMemEval: 470 non-abstention questions; ceiling holds in 100 cells | 0 violations | `longmemeval_stream_results.json` → `ceiling_check` |
| M2 | K=50 mixed +33.2 [+28.9,+37.4] = access +29.1 [+24.9,+33.2] + query +4.0 [+2.3,+6.0] (abstract: "29.1 of 33.2") | | `contrasts.50.all.{mixed_keepall_dense_vs_recency_recency, paper_order.*}` |
| M3 | Table tab:lme rows (retention / dense / access / query): 3.6/2.3/+31.1/+2.1; 6.4/4.3/+29.1/+4.0; 14.9/8.5/+24.9/+8.3; 30.0/16.4/+17.0/+16.2; ∞ 100.0/33.4 | | `grid.K.recency.{oracle.retention,dense.recall}`, `contrasts.K.all.paper_order` (script-checked 2026-12-08) |
| M4 | Mixed contrast +33.2 at every K; reverse-order access 0 at every K | | `contrasts.K.all.mixed_…`, `reverse_order.access` |
| M5 | Shapley at K=50: access +14.6, query +18.6 | | `contrasts.50.all.shapley` |
| M6 | Full-history dense 33.4 [29.1,37.7]; dense − Jaccard +3.6 [−1.9,+8.9]; full-history oracle 98.7 (6 questions have >5 evidence turns) | | `grid.*.keep_all.*`, `contrasts.*.all.dense_vs_jaccard_keep_all` |
| M7 | Single-evidence subset (174): access +58.0, query +9.8, full-history dense 68.4 | | `contrasts.50.single_evidence.paper_order`, `grid.50.keep_all.dense.recall_single` |
| M8 | Frequency 47.7 vs recency 30.0 at K=200 (**post hoc**, labelled in paper) | | `grid.200.{frequency,recency}.oracle.retention` |
| F1 | LoCoMo future-oracle retention 40.2 / 62.6 [58.6,67.7] / 96.9 / 100.0 at K=25/50/100/200 | | `future_oracle_results.json` → `locomo.K.future_oracle` |
| F2 | Headroom at K=50 +53.4 [+49.8,+57.8] over best online rule (random, 9.2) | | `locomo.50.headroom_vs_best_online` |
| F3 | 59–116 distinct evidence turns per LoCoMo conversation | | `locomo.distinct_evidence_turns_per_conversation` |
| F4 | Online rules reproduce committed LoCoMo retention exactly | assert | `future_oracle_study.py` regression assertion |

### Related-work numbers (quoted from the cited papers; notes in a local file, not committed)
| ID | Claim | Source |
|---|---|---|
| W1 | Mem0 table ranks systems using 127 to 26,031 tokens per query in one LoCoMo table | Chhikara et al. 2025 (arXiv 2504.19413), Table 2 |
| W2 | A-MEM GPT-4o-mini rows range 432 to 16,977 tokens; the LoCoMo baseline uses the complete preceding conversation | Xu et al. 2025 (arXiv 2502.12110 v11), main results table |
| W3 | Zep 1.6k-token memory beats a 115k-token full-context baseline on LongMemEval-S (63.8 vs 55.4 with gpt-4o-mini) | Rasmussen et al. 2025 (arXiv 2501.13956) |
| W4 | LongMemEval reports a 30–60% decline from oracle evidence sessions to full history | Wu et al. 2024 (arXiv 2410.10813) |
| W5 | MemoryAgentBench already runs compute-matched comparisons (App. J) | Hu et al. 2025 (arXiv 2507.05257 v4) |

### Study D: released session summaries (Sec. 5.2 sentence, Appendix "Released session summaries")
Predictions D1–D5 in `neurips_experiments/PREDICTIONS_2026-12.md`, committed in cb5fbef before scoring.
Source: `results/extensions/locomo_released_summary_results.json` (`neurips_experiments/locomo_released_summary_study.py`).

| ID | Claim in paper | Value | Field |
|---|---|---|---|
| D1 | Containment: raw 9.8 [7.7,12.0], observations 20.5 [17.0,24.3], summaries 19.0 [15.6,22.7], all raw turns 67.0 [61.9,71.6] | | `coverage.{R,O,L,R_inf}` |
| D2 | Summaries − raw +9.2 [+6.2,+12.6]; L > R in 10/10 conversations | | `contrasts.L_minus_R`, `n_conversations_L_gt_R` |
| D3 | Without temporal questions +5.9 [+2.9,+8.7] | | `excluding_category_2.L_minus_R` |
| D4 | All raw turns − summaries 48.0 [42.1,53.3]; summaries − observations −1.5 [−4.5,+2.4] | | `contrasts.R_inf_minus_L`, `contrasts.L_minus_O` |
| D5 | Control 2.0–4.2% for bounded memories, 13.4% for all raw turns | R 2.0, O 2.0, L 4.2, R∞ 13.4 | `control.*` |
| D6 | 6–13 of 19–32 sessions' summaries fit the budget | | `config.items_kept` |
| D7 | Temporal questions: summaries 20.4 but 8.9 on another conversation, so containment is unreliable on dates (**post hoc**; the earlier "because they state absolute dates" reading was withdrawn) | 20.4 / 8.9 | `by_category.2`; `locomo_notes_posthoc_control_by_category.json` → `by_category.2.L` |
| D8 | First Qwen summarizer stopped before scoring (over budget) | | PREDICTIONS_2026-12.md, Study C outcome |
| D9 | Body: non-temporal summaries 18.5, raw 12.6 | | `locomo_released_summary_results.json` → `excluding_category_2.{L,R}` |

### Study E: our notes summarizer (Sec. 5.2 sentence, Appendix "Summarizing memories", Limitations)
Pre-registered in 2c1d820 after a LongMemEval-only length pilot (`results/extensions/notes_pilot_longmemeval.json`).
Source: `results/extensions/locomo_notes_results.json` (`neurips_experiments/locomo_notes_study.py`);
post hoc: `results/extensions/locomo_notes_posthoc_control_by_category.json` (`locomo_notes_posthoc.py`).

| ID | Claim in paper | Value | Field |
|---|---|---|---|
| E1 | Notes ≤120 words; merge limit half of inputs | design | `config.NOTE_CAP`, `locomo_notes_study.update` |
| E2 | 41 of 144 merges cut (Limitations: 28%) | 41/144 = 0.285 | `config.length_control.{merges_cut,n_merges}` |
| E3 | Notes contain 34.6 [31.7,37.8]; +24.8 [+21.6,+27.8] over raw, 10/10 conversations; 32.4 [25.1,38.4] below all raw | | `coverage.N`, `contrasts.N_minus_R`, `n_conversations_N_gt_R`, `contrasts.R_inf_minus_N` |
| E4 | Control 8.7, highest of bounded memories | 8.7 vs 2.0/2.0/4.2 | `control.*` |
| E5 | Temporal: notes 49.6 own, 23.2 control (**post hoc**) | | posthoc `by_category.2.N` |
| E6 | Non-temporal: notes 29.6 vs raw 12.6, +17.0 [+13.9,+19.8], control 3.9; summaries 18.5, observations 26.4 | | `excluding_category_2.*`, `excluding_category_2.N_minus_R`; posthoc `excluding_category_2.N.control` |

## Figure: decomposition terms vs K (added 2026-12-09)
Script: `neurips_experiments/fig_decomposition_k.py` -> `NAACL/submission/fig_decomp_k.pdf`. Every plotted value is written to `results/extensions/fig_decomp_k_values.json`. The script reads the JSONs directly, so no value is transcribed by hand.

| # | Claim | Value | JSON field |
|---|---|---|---|
| G1 | LoCoMo access / query awareness per K (25, 50, 100, 200) | +48.3/+2.7, +44.0/+7.0, +38.3/+12.7, +27.8/+23.2 | `locomo_stream_results.json` -> `contrasts.K.{access_keepall_dense_vs_recency_dense, query_awareness_recency_dense_vs_recency_recency}` (equal to Table tab:locomo, checked 2026-12-09) |
| G2 | LongMemEval access / query awareness per K | +31.1/+2.1, +29.1/+4.0, +24.9/+8.3, +17.0/+16.2 | `longmemeval_stream_results.json` -> `contrasts.K.all.paper_order` (equal to row M3) |

### Task 3: BM25 and dense + cross-encoder selection (in the paper: LoCoMo paragraph "Retrieval is not saturated on dialogue" uses T8, T11-T13; appendix `app:selectors` and Table `tab:selectors` (generated by `make_selector_table.py`) use T1-T14; Limitations sentence on the reranker)
Pre-specification: `design/prespec_task3_selection.md`. Predictions: `neurips_experiments/PREDICTIONS_2026-12.md`
(Task 3 section), committed in 4fc82d2 and pushed 2026-12-09 07:41 UTC, before any grid was run with the new rules.
Code: b32bf42. Sources (new files; the committed result files are unchanged):
`results/neurips/study_results_task3.json` and `per_question_records_task3.jsonl` (`study.py`),
`results/neurips/squad_stream_results_task3.json` (`squad_stream_study.py`),
`results/naacl/locomo_stream_results_task3.json` (`locomo_stream_study.py`).
Rules: `bm25` = rank_bm25 0.2.2 BM25Okapi (k1 1.5, b 0.75, epsilon 0.25) over the retained items; `dense_rerank` =
dense top 20 reordered by cross-encoder/ms-marco-MiniLM-L-6-v2@233902d. all-mpnet-base-v2 loaded at e8c3b32.
Recall in %, contrasts and gaps in pp; brackets are 95% paired bootstrap CIs (episodes / questions / 10 conversations).

| ID | Claim | Value | Source / field |
|---|---|---|---|
| T1 | Every existing cell reproduces exactly: 1,574 synthetic, 152 SQuAD and 527 LoCoMo committed values, 30,000 records line for line; only the cell count changes, by design | 0 mismatches | `neurips_experiments/task3_reproduction_check.py` (prints REPRODUCTION OK) |
| T2 | Ceiling holds in every cell with the new columns | 0 violations in 70 (synthetic) / 35 (SQuAD) / 112 (LoCoMo) cells | `ceiling_check` in each `*_task3.json` |
| T3 | Synthetic, informative queries, K = 5: `bm25` and `dense_rerank` equal oracle (= retention) under every retention rule; all four new contrasts are 0.0. Same in the budget and density sweeps | keep_all 100.0, recency 46.8, random 46.8, frequency 45.8, type_oracle 70.3 | `study_results_task3.json` → `retention_selection_matrix.informative.*`, `contrasts.{bm25_vs_jaccard,dense_rerank_vs_dense}_given_*`, `budget_sweep`, `distractor_sweep` |
| T4 | Synthetic, uninformative queries: `bm25` selects exactly the ids `recency` selects (pipeline check) | 3,000 of 3,000 questions | `per_question_records_task3.jsonl`; `task3_reproduction_check.py` |
| T5 | SQuAD recall, keep_all / recency buffer: `bm25` 95.7 [93.0, 97.7] / 52.7 [47.0, 58.7]; `dense_rerank` 98.0 [96.3, 99.3] / 53.0 [47.3, 59.0] (Jaccard 91.7 / 51.7, dense 97.7 / 53.3, oracle 100.0 / 53.3) | | `squad_stream_results_task3.json` → `matrix.{keep_all,recency}.*` |
| T6 | SQuAD: `bm25` − Jaccard +4.0 [+1.3, +6.7] (keep_all), +1.0 [+0.0, +2.3] (recency); `dense_rerank` − dense +0.3 [−1.3, +2.0] (keep_all), −0.3 [−1.0, +0.0] (recency) | | `contrasts.{bm25_vs_jaccard,dense_rerank_vs_dense}_given_{keep_all,recency_buffer}` |
| T7 | SQuAD gap to oracle, keep_all: Jaccard 8.3 [5.3, 11.3], `bm25` 4.3 [2.3, 7.0], dense 2.3 [1.0, 4.0], `dense_rerank` 2.0 [0.7, 3.7] | | `gap_to_oracle.keep_all.*.gap` |
| T8 | LoCoMo recall with all turns (keep_all): `bm25` 53.3 [50.1, 56.5], `dense_rerank` 64.1 [60.3, 67.5] (Jaccard 24.5, dense 51.2) | | `locomo_stream_results_task3.json` → `grid.50.keep_all.*` |
| T9 | LoCoMo recall, recency buffer at K = 50: `bm25` 6.0 [4.3, 7.6], `dense_rerank` 7.8 [6.4, 9.3] (Jaccard 4.5, dense 7.1, oracle = retention 9.0) | | `grid.50.recency.*` |
| T10 | LoCoMo `bm25` − Jaccard: +28.8 [+25.9, +31.5] with all turns; recency buffer +0.6 [+0.0, +1.3] / +1.5 [+0.7, +2.3] / +4.8 [+3.3, +6.8] / +8.6 [+6.5, +11.1] at K = 25 / 50 / 100 / 200 | | `contrasts.K.bm25_vs_jaccard_given_{keep_all,recency_buffer}` |
| T11 | LoCoMo `dense_rerank` − dense: +12.9 [+9.8, +16.0] with all turns; recency buffer +0.5 [+0.2, +1.0] / +0.7 [+0.2, +1.2] / +2.5 [+1.1, +3.8] / +4.5 [+3.0, +6.1] at K = 25 / 50 / 100 / 200 | | `contrasts.K.dense_rerank_vs_dense_given_{keep_all,recency_buffer}` |
| T12 | LoCoMo gap to oracle, the two named cells. All turns: `dense_rerank` 35.9 [32.2, 39.6], dense 48.8 [43.4, 53.7], `bm25` 46.7 [43.3, 49.8], Jaccard 75.5 [73.4, 77.8]. Recency buffer K = 50: `dense_rerank` 1.2 [0.7, 1.6], dense 1.9 [1.2, 2.6], `bm25` 3.0 [2.0, 4.0], Jaccard 4.5 [3.4, 5.8] | | `gap_to_oracle.50.{keep_all,recency}.*.diff` |
| T13 | LoCoMo pool recall (evidence turn in the dense top 20), all turns: 70.7 [66.4, 74.9]. Of the 35.9 pp `dense_rerank` gap, 29.3 pp is lost before the cross-encoder sees the turn and 6.6 pp in reranking. Recency buffer K = 50: pool 8.2 of 9.0 retained; 0.8 pp lost before, 0.4 pp in reranking | | `rerank_pool_recall.K.ret.{pool_recall, lost_before_reranking, lost_in_reranking}` |
| T14 | **Post hoc** (comparison chosen after seeing results; not a pre-specified contrast, no paired interval computed): on LoCoMo with all turns, `bm25` (53.3) is above dense (51.2) on point estimates; in every bounded LoCoMo cell `bm25` is at or below dense, and on SQuAD in every retention rule except random (40.0 vs 39.7) | 53.3 vs 51.2 | `grid.*.keep_all.{bm25,dense}.recall`, `grid.K.ret.*`, SQuAD `matrix.*` |

### Task 2: human labels for the LoCoMo retention audit (in the paper: Section 5 "Derived memories" uses H5; Limitations; appendix "Auditing the rules" uses H5; appendix "Human audit" paragraph uses H1-H7, H9-H10)
Prediction: `neurips_experiments/PREDICTIONS_2026-12.md` (Task 2 section; written 2026-12-04, emailed that day,
committed 2026-12-16). Labels frozen as label-only copies, `results/naacl/human_audit/labels_annotator_{A,B}.csv`
(`neurips_experiments/human_audit_freeze.py`), and pushed in 794ca13 before the audit key, the model annotations or the
audit results were opened. Annotator A is an author; Annotator B is external. Neither saw the other's labels.
Source: `results/naacl/locomo_human_audit.json` (`neurips_experiments/locomo_human_audit.py`). Definitions, cell weights
and bootstrap are those of `locomo_judge_audit.py` (5,000 draws, seed 20261012, resampling within stratum); the script
reproduces the model audit's 52.9% [39.4, 65.6] and its conversation-clustered CI exactly (`tests/test_human_audit.py`).
Kappa and raw agreement are over the 80 audited items (20 per stratum, so judge and citation labels are 50/50 by design);
weighted agreement is population-weighted, the R2 metric. Brackets are 95% bootstrap CIs.

| ID | Claim | Value | Source / field |
|---|---|---|---|
| H1 | Annotators A and B agree on 71 of 80 items (88.8% [81.2, 95.0]); Cohen's kappa 0.74 [0.57, 0.89]; population-weighted agreement 84.7 [71.7, 95.4] | 0.741 | `agreement.A_vs_B.{kappa,raw_agreement,weighted_agreement}` + `_ci95` |
| H2 | Human vs. Gemini judge: kappa A 0.65 [0.50, 0.80], B 0.57 [0.43, 0.73]; raw agreement 82.5 / 78.8; weighted agreement 82.4 [69.3, 92.6] / 75.4 [61.5, 88.4] (model audit: 76.9, R2) | | `agreement.{A,B}_vs_judge.*` |
| H3 | Human vs. citation rule: kappa A 0.15 [0.00, 0.30], B 0.07 [−0.07, 0.23]; raw agreement 57.5 / 53.8; weighted agreement 65.7 [53.1, 76.4] / 58.7 [44.8, 71.3] (model audit: 58.1, R2) | | `agreement.{A,B}_vs_citation.*` |
| H4 | Human vs. model-labelled audit: kappa A 0.70 [0.52, 0.85], B 0.61 [0.42, 0.78]; raw agreement 86.2 / 82.5; weighted agreement 77.8 [64.4, 90.4] / 76.4 [62.9, 89.3] | | `agreement.{A,B}_vs_model_audit.*` |
| H5 | Human-labelled coverage: A 56.7% [43.7, 66.9]; B 50.6% [36.7, 63.6]; on the 71 items where they agree 57.5% [43.3, 69.4]. Conversation-clustered CIs: [45.9, 65.5] / [42.4, 58.2] / [46.0, 67.7] | 0.567 / 0.506 / 0.575 | `coverage.{A,B,agreed_items}.{point,ci95_stratified,ci95_conversation_cluster}` |
| H6 | Bounds from the two labellings: both say yes 46.0% [31.6, 59.5]; either says yes 61.3% [49.7, 70.6] | | `coverage.{both_yes,either_yes}` |
| H7 | Every item A labelled answerable was also credited by the judge (26/26); for B, 24/25. 8 of the 9 A–B disagreements are on items the judge credited (4 cited, 4 uncited), 1 is uncited & judge-no, none is cited & judge-no | 0 / 1 judge-no yeses; 4/4/1/0 | `agreement.{A,B}_vs_judge.confusion`, `a_b_disagreements` |
| H8 | Borderline items: none (neither annotator used the "no (borderline: …)" form) | 0 / 0 | `borderline` |
| H9 | Items A tagged "date in question not in notes" (M032, M043): both annotators say no (the judge credited M043). Excluding them: kappa 0.74 [0.56, 0.88]; coverage A 59.4 [47.3, 69.2], B 53.0 [38.9, 65.1], agreed 61.0 [47.7, 70.6] | | `date_in_question_items` |
| H10 | Pre-registered prediction (68–74%, above 53%): **range failed** for A, B and agreed items; "above 53%" holds on the point estimate for A (56.7) and agreed items (57.5) but not for B (50.6), and every CI includes 53% | | `prediction.outcome` |
