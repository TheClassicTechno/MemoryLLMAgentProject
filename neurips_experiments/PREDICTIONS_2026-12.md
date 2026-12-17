# Pre-registered predictions: LongMemEval replication and future-oracle retention

Written 2026-12-08, **before any retention or selection rule was run on LongMemEval and before
the future-oracle rule was implemented**. Committed to git before the result files exist, so the
commit history fixes the order.

What had been looked at when this was written:
- LongMemEval-S (cleaned) structure only: 500 questions; 470 non-abstention questions, each with
  at least one `has_answer` turn; 174 with exactly one evidence turn, 296 with more than one;
  streams of 396–616 turns (median 491); sessions in date order in only 289 of 500 streams.
- Existing LoCoMo results (`results/naacl/locomo_stream_results.json`): recency retention rate
  4.0 / 9.0 / 18.4 / 35.7 % at K = 25 / 50 / 100 / 200.

## Study A: LongMemEval (onboarding Task 8), `neurips_experiments/longmemeval_stream_study.py`

Design, fixed in advance:
- Data: `longmemeval_s_cleaned.json` (xiaowu0162/longmemeval-cleaned, MIT license),
  SHA-256 `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`.
- Population: the 470 non-abstention questions. Abstention (`_abs`) questions are excluded
  because their answer is "not in the history".
- Stream: one stream per question. Its haystack sessions are sorted by date (stable sort), then
  flattened into turns rendered `"role: content"`. The question is asked after the stream.
- Evidence: the turns flagged `has_answer`.
- **Primary metric (strict):** a question counts as retained if *all* its evidence turns are in
  the buffer, and as recalled if all are in the exposed top-k set. Secondary metrics: (i) the
  same metric on the 174 single-evidence questions, for comparability with LoCoMo; (ii) *any*
  evidence turn retained/recalled.
- Retention: keep_all, recency, random, frequency. These are study.py's rules; frequency uses
  an exact re-implementation (tested equal to `study.retain`) only because the original is too
  slow on 500-turn streams. Selection: random, recency, jaccard, dense (all-mpnet-base-v2),
  oracle. Oracle exposes retained evidence turns first, then fills by recency. k = 5.
- Budgets K in {25, 50, 100, 200} turns; headline K = 50, the same as LoCoMo.
- Independent unit: the question (each has its own stream). Percentile bootstrap over
  questions, 2,000 resamples, paired for contrasts. Seed 20261208.

Predictions:
- **A1** Recall <= retention rate in every cell. This holds by construction and is checked as a
  pipeline assertion, not reported as a finding.
- **A2 (main)** At K = 50, in the paper's attribution order, the access term
  (keep_all+dense − recency+dense) is larger than the matched-access query-awareness term
  (recency+dense − recency+recency).
- **A3** Recency retention at K = 50 is below 20% on the strict metric.
- **A4** In the reverse order, the access term is exactly 0 at every K >= k. This is structural:
  a recency selector reads the last k turns whatever the buffer holds.
- **A5** Retrieval is not saturated: keep_all+dense strict recall is below 80%, and below the
  keep_all+oracle value (100%).
- **A6** The matched-access query-awareness term grows with K (as on LoCoMo).

Kill / weakening: if A2 fails, the "access dominates the mixed comparison" finding does not
transfer to LongMemEval, and the paper says so.

## Study B: future-oracle (Belady-style) retention (onboarding Task 5), `neurips_experiments/retention_ext.py`

Rule (privileged, like type-oracle): it sees every query that will be asked of the stream, and
keeps up to K items so as to maximize the number of queries whose required items are all
retained (greedy max coverage, ties broken by recency). Remaining capacity is filled by recency.

- **B1 (bound, not finding)** In streams with one or two queries (synthetic, SQuAD,
  LongMemEval), the needed items are no more than K at every budget we use, so future-oracle
  retention is 100% by construction. Headroom there is simply 100% minus the best online rule.
  It will be reported as an upper bound, not as an achievable rate.
- **B2** On LoCoMo, where about 112 questions share one buffer, future-oracle retention is
  well below 100% at small K. At K = 50 we predict 40–80%, i.e. at least 30 pp above the best
  online rule (9.2%).
- **B3** On LoCoMo, future-oracle retention is below 100% at K = 25 and reaches at least 90%
  by K = 200.

---

## Outcomes (appended 2026-12-08 AFTER the runs; the predictions above are unchanged)

Sources: `results/extensions/longmemeval_stream_results.json`, `results/extensions/future_oracle_results.json`.
Brackets are 95% bootstrap CIs.

**Study A (LongMemEval, 470 questions, strict metric):**
- A1 holds: 0 ceiling violations in 100 cells (this holds by construction).
- A2 **holds**: at K=50 the access term is +29.1 pp [+24.9, +33.2] and the query-awareness term
  is +4.0 pp [+2.3, +6.0] (the CIs don't overlap). Mixed contrast: +33.2 pp [+28.9, +37.4].
- A3 holds: recency retention at K=50 is 6.4% [4.3, 8.7].
- A4 holds: the reverse-order access term is exactly 0.0 at every K (structural).
- A5 holds: keep_all+dense recall is 33.4% [29.1, 37.7]. Correction to the wording above:
  keep_all+oracle is 98.7%, not 100%, because 6 questions have more than k=5 evidence turns, so
  no top-5 set can contain them all.
- A6 holds: the query-awareness term is +2.1 / +4.0 / +8.3 / +16.2 pp at K = 25 / 50 / 100 / 200.

**Study B (future oracle):**
- B1 holds: 100% on synthetic, SQuAD and LongMemEval at every budget (by construction).
- B2 holds: LoCoMo K=50 is 62.6%, +53.4 pp [+49.8, +57.8] over the best online rule (random, 9.2%).
- B3 holds: LoCoMo is 40.2% at K=25 and 100.0% at K=200.

**Not pre-registered (exploratory, label as post hoc if used):**
- On LongMemEval, frequency retention beats recency at K=200 (47.7% vs 30.0% strict), unlike
  LoCoMo, where frequency was the worst rule at every K.
- Dense vs. Jaccard with full history: +3.6 pp [-1.9, +8.9], not distinguishable.
- Single-evidence subset (174 questions) at K=50: access +58.0 pp, query awareness +9.8 pp.

---

# Study C: query-blind recursive summarization on LoCoMo (Step 6 / onboarding Task 7)

Pre-registered 2026-12-08, before any summary was generated or scored. Written after the
Study A/B outcomes above. Feasibility checks only: one summary update was timed on Qwen3.5-9B
(97 s; its output was not scored), and Qwen3.5-27B was timed with made-up notes (too slow on
this machine, so no LLM judge is used; see Limitations).

Script: `neurips_experiments/locomo_summary_study.py`.

## Memories compared, per conversation, at a matched whitespace-token budget
Budget B_c = the whitespace-token count of the K=50 raw recency buffer, as committed in
`results/naacl/locomo_stream_results.json` → compressed["50"].token_budget_per_conversation
(975–1,316 words).
- **R** raw turns: recency buffer of the last 50 turns (the existing Section 5.1 buffer).
- **O** LoCoMo's released observations: most recent observations fitting B_c
  (`locomo_stream_study.token_budget_recency`).
- **L** LoCoMo's released session summaries: most recent session summaries fitting B_c.
- **S** our recursive summary: Qwen3.5-9B (Ollama, think=false, temperature 0, seed 20261208,
  num_ctx 8192, num_predict = 2 × B_c). After each session it rewrites a single memory from
  (current memory, new session with its date). It is query-blind: no question is ever shown.
  The final memory is truncated to B_c words if longer; the overflow rate is reported.
  Prompt (fixed here):
    system: "You maintain the long-term memory of an assistant that will later be asked unknown
    questions about a conversation between {A} and {B}."
    user: "Current memory (at most {B_c} words):\n{memory or '(empty)'}\n\nNew session, dated
    {date}:\n{speaker: text lines}\n\nRewrite the memory so that it includes the important
    information from the new session while keeping the important earlier information. Keep
    concrete facts: names, events, places, dates, plans, preferences, and changes. Convert
    relative times such as "yesterday" or "last week" into absolute dates using the session
    date. Write at most {B_c} words. Output only the memory."
- **R∞** (reference): all raw turns, unbounded.

## Metric
Deterministic answer containment, `locomo_provenance_validation.contains_answer` (unchanged): a
memory covers a question if every content token of the normalized gold answer occurs in the
memory text. Memory text has no added date prefixes. Population: the same 1,122 questions as
Section 5.1. The one answer with no content tokens counts as not covered.
**Control (false positives):** containment scored against the same memory type of a different
conversation, (c+1) mod 10.
Independent unit: conversation; percentile bootstrap over the 10 conversations, 2,000
resamples, paired for contrasts.
Breakdowns: by LoCoMo category, and excluding category 2 (temporal), because raw turns state
relative dates while S is told to resolve them.

## Predictions
- **C1** S covers more questions than R at the matched budget: paired diff S − R > 0, with the
  95% CI excluding 0.
- **C2** S covers at least 30 pp fewer questions than unbounded raw turns R∞.
- **C3** The control's containment is at most 15% for every memory type.
- **C4** No directional prediction for S vs O or S vs L (exploratory, two-sided).
- **C5** C1 still holds when category 2 is excluded.

## Limitations stated in advance
Containment is not human-validated. It under-credits paraphrase and inference (category 3
answers are long and inferential) and can over-credit common short answers (hence the
control). No LLM judge or human labels were feasible here; validating S/O/L/R coverage with
human labels is left to the Task 2 annotation protocol. S uses one model, one prompt and one
seed.

## Amendment A1 to Study C (2026-12-08, before any coverage was scored)
**What was observed.** The first run was stopped after 4 updates of conversation 0, before any scoring.
Only word counts and the start and end of each memory were inspected, not answer containment.
The model appended each session in date order rather than rewriting. Memory length went
332 → 1,047 → 1,549 → 1,843 words against B_0 = 1,194, and the fourth update used 2,303 of the
2,388-token output cap. Later updates would therefore be cut at the cap, so the newest sessions
would never enter the memory. Truncating the final memory to its first B_c words would also keep
only the oldest sessions. S would then measure "the first few sessions", not recursive summarization
at the budget. In addition, carrying an over-budget memory gives S more working memory than B_c.

**Change.** After each update, if the memory has more than B_c words, it is rewritten by a
query-blind compression prompt (text fixed in `locomo_summary_study.py`, `COMPRESS`). This is
repeated up to 3 times. If the memory is still over B_c, it is cut to its first B_c words. The
memory carried to the next session, and the final memory, therefore always fit B_c. The number of
compressed updates, compression calls and hard cuts is reported.

The four discarded updates are not used. Predictions C1–C5, the metric, the control and the
population are unchanged.

## Amendment A2 to Study C (2026-12-08, before any coverage was scored)
**What was observed.** Under A1, 6 updates of conversation 0 ran. Only word counts, the finish reasons
and the end of the memory were inspected, not answer containment. In updates 5 and 6, all three
compression calls finished normally but stayed over B_0 = 1,194 words, so both memories were hard-cut.
The cut dropped the end of the newest session, and each such update took about 10 minutes, which
puts the full run at about 40 h.
**Change.** The compression prompt now asks for at most round(0.7 × B_c) words. The limit that is
enforced is still B_c, and the hard cut after the last try is unchanged. Compression is tried at
most 2 times instead of 3. The update prompt is unchanged from the pre-registration. All earlier
updates were discarded and the run restarts from the first session. Predictions C1–C5, the metric,
the control and the population are unchanged.

## Study C outcome (2026-12-08): stopped before scoring; no coverage computed
Under A2, updates 5 and 6 of conversation 0 again ended in a hard cut. A direct check showed the cause.
When asked to compress a 1,468-word memory, Qwen3.5-9B (think=false, temperature 0) returned it
word for word unchanged, so retries cannot help. Putting the memory before the instruction did not
fix it either (1,468 → 1,468 identical; 1,418 → 1,384). Every further change to the prompt would be
a third amendment chosen after seeing outputs, so the study was stopped. **No answer-containment
score was ever computed**, and C1–C5 are untested. The paper keeps its statement that
summarization at a matched budget is not evaluated. The script and the amendments are kept as a
record. A future attempt should fix length control before pre-registering, for example by
summarizing each session separately into a short note, or by using a model that follows word limits.

---

# Study D: LoCoMo's released session summaries at the matched budget (replaces Study C for now)

Pre-registered 2026-12-08, before any answer-containment score was computed for any memory type
(Study C was stopped before scoring). Script: `neurips_experiments/locomo_released_summary_study.py`.
What has been looked at so far: summary word counts only. At B_c, the most recent 6–13 of 19–32
session summaries fit per conversation (1,068 / 1,050 / 1,151 / 1,149 / 960 / 1,179 / 901 / 1,052 /
1,215 / 1,299 words for conversations 0–9). The 50 raw turns span roughly the last 2–3 sessions.

**Memories** (as in Study C, without S): **R** the last 50 raw turns (budget B_c = its whitespace-token
count); **O** the most recent released observations fitting B_c; **L** the most recent released
session summaries fitting B_c; **R∞** all raw turns. All are built with Study C's code, unchanged.
**Metric, population, control, bootstrap:** identical to Study C (contains_answer; the 1,122
questions; control = conversation (c+1) mod 10; 2,000 resamples over the 10 conversations, paired).
L is a summarizing memory we did not build. Its summaries were written per session by the
dataset's authors and are not budget-aware. Results speak to "a summary memory at a matched
budget", not to a summarizer under our control.

## Predictions
- **D1** L covers more questions than R: paired L − R > 0, 95% CI excluding 0.
- **D2** L covers at least 20 pp fewer questions than R∞ (paired R∞ − L ≥ 20 pp).
- **D3** The control's containment is at most 15% for every memory type.
- **D4** No directional prediction for L vs O (exploratory, two-sided).
- **D5** D1 still holds when category 2 (temporal) is excluded.
Kill / weakening: if D1 fails, the paper says that at a matched budget, released summaries did not
cover more answers than raw recent turns under this metric.
Known bias, stated in advance: containment under-credits paraphrase, which works against L and O
relative to R and R∞.

## Study D outcomes (appended 2026-12-08 AFTER the single scoring run; predictions above unchanged)
Source: `results/extensions/locomo_released_summary_results.json`. Brackets are 95% bootstrap CIs
over conversations. Containment: R 9.8 [7.7, 12.0]; O 20.5 [17.0, 24.3]; L 19.0 [15.6, 22.7];
R∞ 67.0 [61.9, 71.6].
- **D1 holds:** L − R = +9.2 pp [+6.2, +12.6]; L > R in 10/10 conversations.
- **D2 holds:** R∞ − L = +48.0 pp [+42.1, +53.3].
- **D3 holds on point estimates, not on CIs:** the controls are R 2.0, O 2.0, L 4.2, R∞ 13.4 [11.8, 15.4].
  R∞'s upper bound passes 15%. The whole other conversation matches 13.4% of answers, so
  containment over-credits long unbounded text, and R∞'s 67.0 is an overestimate.
- **D4 (exploratory):** L − O = −1.5 pp [−4.5, +2.4], not distinguishable.
- **D5 holds:** excluding category 2 (842 questions), L − R = +5.9 pp [+2.9, +8.7].

**Not pre-registered (post hoc, label as such if used):** on category 2 (temporal, n = 280), L covers
20.4%, against R 1.4%, O 2.9% and R∞ 10.7%. The released summaries state absolute dates that the
raw turns express relatively. Excluding category 2, O (26.4%) is above L (18.5%).

---

# Study E: a summarizing memory under our control (per-session notes, hierarchical merging)

Pre-registered 2026-12-08, before the method was run on LoCoMo. Script:
`neurips_experiments/locomo_notes_study.py`. What was known when this was written: the Study D
results (R 9.8, O 20.5, L 19.0, R∞ 67.0, controls), the Study C failure, and the length-control
pilot below. No LoCoMo note has been generated.

**Memory N (query-blind).** After each session, Qwen3.5-9B (Ollama, think=false, temperature 0,
seed 20261208, num_ctx 8192) writes one note about that session, asked for at most 120 words with a
hard cap of 120. The memory is the list of notes. While the total exceeds B_c, the two oldest notes
are merged into one note limited to half their combined words; the prompt asks for 70% of that
limit. Over-limit outputs are cut to the limit, and the cuts are counted. The final memory always
fits B_c. The prompts are fixed in the script (`NOTE`, `MERGE`).

**Length-control pilot (LongMemEval-S only, never LoCoMo; nothing scored).**
`results/extensions/notes_pilot_longmemeval.json`: 2 histories, 27 sessions of 200–1,000 words.
- Pilot 1: merge prompt v1, asking for 100% of the limit, budget 1,150. Notes 0/27 cut; merges
  2/3 cut, at about 2× the limit (the model concatenated the notes).
- Pilot 2: merge prompt v2 (instruction first, "shorter", the current word count, asking for 70%),
  budget 600. Notes 0/27 cut; merges 1/12 cut (105 words vs. a limit of 102); median output 61% of
  the limit. Freeze criterion, set before piloting: ≥ 95% of updates without a cut. Met: 26/27.
- Settings frozen as in pilot 2. Gate for LoCoMo: if more than 10% of LoCoMo merges are cut, the
  paper reports that, and E1 is read with that caveat.

**Metric, population, control, bootstrap:** identical to Studies C/D (contains_answer; 1,122
questions; control = conversation (c+1) mod 10; 2,000 resamples over the 10 conversations, paired).

## Predictions
- **E1** N covers more questions than R: paired N − R > 0, with the 95% CI excluding 0.
- **E2** N covers at least 20 pp fewer questions than R∞.
- **E3** The control's containment is at most 15% for each bounded memory (R, O, L, N). R∞ is
  reported as is (its control is known to be 13.4%).
- **E4** No directional prediction for N vs L or N vs O (exploratory, two-sided).
- **E5** E1 still holds when category 2 is excluded.
Kill / weakening: if E1 fails, the paper says that our summarizer did not beat raw recent turns at a
matched budget under this metric.

## Study E outcomes (appended 2026-12-08 AFTER the single scoring run; predictions above unchanged)
Source: `results/extensions/locomo_notes_results.json`. 272 sessions, 0 errors; 11–15 notes kept per
conversation. Brackets are 95% bootstrap CIs over conversations.

**Length-control gate: MISSED.** 41 of 144 merges (28.5%) exceeded their limit and were cut
(the pre-registered threshold for a caveat was 10%; the pilot had 1/12). Also 1 of 272 notes was cut
(125 words vs. 120). In total 2,284 words were cut. By design, every cut falls on merged, older
content. As pre-registered, this is reported, and E1 is read with that caveat. The protocol was
not changed.

Coverage: R 9.8, O 20.5, L 19.0, **N 34.6 [31.7, 37.8]**, R∞ 67.0. Controls: R 2.0, O 2.0, L 4.2,
**N 8.7 [5.9, 11.9]**, R∞ 13.4.
- **E1 holds:** N − R = +24.8 pp [+21.6, +27.8]; N > R in 10/10 conversations.
- **E2 holds:** R∞ − N = +32.4 pp [+25.1, +38.4].
- **E3 holds:** every bounded memory's control is ≤ 15%. N's (8.7%) is the highest.
- **E4 (exploratory):** N − L = +15.6 pp [+11.9, +19.9]; N − O = +14.1 pp [+9.8, +19.3].
- **E5 holds:** excluding category 2, N − R = +17.0 pp [+13.9, +19.8] (N 29.6, R 12.6).

**POST HOC (not pre-registered; done because N's control was the highest):**
`neurips_experiments/locomo_notes_posthoc.py` → `results/extensions/locomo_notes_posthoc_control_by_category.json`.
On category 2 (temporal, n = 280), N covers 49.6%, but its control covers 23.2%. L covers 20.4%, with a
control of 8.9%. Containment is therefore unreliable on date questions for memories dense in
absolute dates: a date answer often matches a date that belongs to another event.
**This corrects the Study D post-hoc reading above** ("summaries state absolute dates"): much of L's
category-2 advantage may be spurious. Excluding category 2, the controls are 2.5 (R), 2.6 (O), 2.6 (L)
and 3.9 (N), and N's own coverage is 29.6. The E5 contrast (+17.0 pp) is therefore the figure to rely on.

---

# Task 3: BM25 and dense + cross-encoder selection (Nick, written 2026-12-09, before any runs)

## Predictions
- **BM25 vs existing rules:** BM25 will beat Jaccard but stay below dense.
- **Dense + cross-encoder vs dense:** a small gain (a few points of recall), not a large one.
- **Gap to the retention ceiling:** the new rules will close some of the gap between recall and
  retention, but a clear gap will remain.
- **Where the gain is largest:** LoCoMo. Its questions often reword what was said and hinge on
  dates, which is where word overlap (Jaccard) and plain similarity (dense) struggle most.
  Re-ranking each candidate together with the question should help most there. SQuAD may also
  improve, but its questions reuse the passage's wording, so the existing rules already do well
  and there is less room to gain.

The new rules change only which retained notes are selected; retention is unchanged by design.

### Outcomes (added 2026-12-11, after the runs)

1. BM25 beats Jaccard but stays below dense: partly held, partly failed.
   - Held: BM25 beats Jaccard on LoCoMo (+28.8 pp, all turns kept) and SQuAD (+4.0 pp, all turns kept). It is at or below dense in every limited-memory LoCoMo setting, and on SQuAD in every retention rule except random.
   - Failed: on LoCoMo with all turns kept, BM25 scores 53.3 vs dense 51.2 (point estimate; no paired interval). On SQuAD with random retention it is 40.0 vs 39.7 (point estimate; no paired interval).
2. The reranker gives only a small gain over dense: failed in one setting.
   - Held with limited memory on LoCoMo (+0.5 to +4.5 pp with recency retention; 0.0 to +5.8 pp across all retention rules) and on SQuAD (+0.3 with all turns kept, −0.3 with recency retention).
   - Failed on LoCoMo with all turns kept: +12.9 pp [+9.8, +16.0], recall 51.2% → 64.1%.
3. The new rules close some of the gap to the retention ceiling, but a clear gap remains: held.
   - How I read "some": the gap narrows by a measurable amount but stays clearly above zero.
   - LoCoMo, all turns kept: gap 48.8 → 35.9 pp. LoCoMo, K=50, recency: 1.9 → 1.2 pp [0.7, 1.6].
   - Not applicable where dense had no gap (synthetic with informative queries; SQuAD with recency retention).
   - Not held on synthetic data with uninformative queries: the gaps are large and the new rules do not consistently narrow them. Under recency retention both score below dense (BM25 31.3, dense_rerank 35.3, dense 35.8; point estimates, no paired interval).
4. Largest gain on LoCoMo: held. The stated reason (rewording and dates) was not tested, because there is no breakdown by question category.

---

# Task 2: human labels for the LoCoMo retention audit (Annotator A)

**Written 2026-12-04, emailed that day, committed 2026-12-16.** Copied from the prediction file
Annotator A (an author; the second annotator, Annotator B, is external) wrote on 2026-12-04, before
opening their annotation sheet or seeing any labels. Only the annotator's name has been removed.

> Dec 4: I predict human coverage will be higher than 53%, roughly between 68% and 74%.
>
> (Reference points known at time of writing, from the onboarding doc: citation rule 82%, Gemini
> judge 74%, model-labelled audit 53%.)

Freeze before unblinding: this section and the label-only copies of both completed sheets
(`results/naacl/human_audit/labels_annotator_{A,B}.csv`, written by
`neurips_experiments/human_audit_freeze.py`) are committed and pushed before
`results/naacl/judge_audit/key.json`, `annotations.json`, `results/naacl/locomo_judge_audit*.json`
or `locomo_judge_audit.py` are read, and before anything is scored.

### Task 2 outcome (appended 2026-12-16 AFTER scoring; the prediction above is unchanged)
Source: `results/naacl/locomo_human_audit.json` (`neurips_experiments/locomo_human_audit.py`); claim map rows H1–H10.
Population-weighted coverage with the cell weights and bootstrap of `locomo_judge_audit.py`; brackets are 95% CIs.
- Annotator A 56.7% [43.7, 66.9]; Annotator B 50.6% [36.7, 63.6]; items where both agree (71/80) 57.5% [43.3, 69.4].
- **68–74%: failed** for A, B and the agreed items. All three are within 5 pp of the model-labelled audit (52.9%).
- **Above 53%:** holds on the point estimate for A and the agreed items, not for B; every CI includes 53%.
- Inter-annotator agreement: Cohen's kappa 0.74 [0.57, 0.89], raw agreement 88.8%.

## Study F: matched-access decomposition by LongMemEval question type (written 2026-12-17, before computing)

Script: `neurips_experiments/longmemeval_by_type.py`. Input: the committed per-question records
`results/extensions/longmemeval_stream_records.jsonl` (Study A). No new retention or retrieval runs.

- **Status: descriptive, not confirmatory.** The per-type point values at K=50 for three cells
  (recency+dense, recency+recency, keep_all+dense) are already in
  `results/extensions/longmemeval_stream_results.json` (`by_type_headline`), and the
  knowledge-update row was seen while planning. Per-type intervals have not been computed.
- **Computed:** for each of the six question types and K in {25, 50, 100, 200}, the mixed contrast
  (keep_all+dense minus recency+recency), its paper-order split into access (keep_all+dense minus
  recency+dense) and query awareness at matched access (recency+dense minus recency+recency), and
  the Shapley average of both orders. Strict recall (`rec_all`). 95% percentile bootstrap over
  questions within the type, 2,000 resamples, seed 20261208, same resampling code as Study A.
- **Sanity check before any per-type number is written:** the all-question contrasts must reproduce
  `contrasts/<K>/all` in the committed JSON exactly (difference 0).
- **Expectations (not tests):** in every type the access term is larger than query awareness at
  matched access at K=50; types with few questions (single-session-preference, n=30) have wide
  intervals and are reported, not interpreted.
- **Output:** `results/naacl/longmemeval_by_type.json` and `.csv`, opened with mode "x".

## Study G: updated facts under matched access (written 2026-12-17, before any code or run)

Script: `neurips_experiments/update_study.py` (imports `study.py`, does not edit it). Reader:
`qwen3.5:9b` via Ollama (digest c97eb11d70b1), `think: false`, temperature 0, seed 0,
`num_predict` 32, the RQ4 system prompt and template. Seed 20261217.

**Construction.** Episodes from `study.generate_episode` (10 facts, 2 questions, distractor density
0.3). For each question's slot, an *update* fact with the same slot and a different value from the
same pool is inserted at a uniformly random position after the original. The gold answer is the
new value; the original value is *stale*. Every fact text and question text is already in the
dense-embedding cache. Each context line carries its arrival position, `[turn t] The <slot> is
<value>.`, listed in arrival order, so the order needed to resolve an update is visible to the
reader in every condition.

**G1: evidence intervention (reader only).** 200 questions, each shown under four contexts of
exactly 3 lines, filled with that episode's other facts in arrival order: A current only,
B stale only, C both (stale before current), D neither. Outcome per answer (normalized exact match,
as in RQ4): *current* (new value), *stale* (old value), *abstain* (no answer: "no information",
"unknown" or similar, listed in the script before the run), *other*.

**G2: decomposition on update questions.** 300 episodes x 2 questions (600), stream length 12.
Cells (k=3): keep_all+dense (full access, query-aware), recency(K=5)+dense, recency(K=5)+recency.
Exposure state per question (current only / stale only / both / neither), then the reader answers
from the exposed facts. Mixed contrast, access and query awareness at matched access (paper order)
on current-answer accuracy; 95% percentile bootstrap over episodes, 2,000 resamples.

**Predictions (fixed now).**
- P1 (G1): current-answer rate A >= 90%; under B the stale answer is given in >= 80% (the reader
  cannot know the fact is outdated); under C the current-answer rate is below A; under D most
  answers are abstentions or other.
- P2 (G2): full access exposes the stale fact together with the current one more often than the
  recency store does (both-state rate keep_all+dense > recency+dense), because recency eviction
  tends to drop the older fact.
- P3 (G2): on update questions the access term on current-answer accuracy is smaller than on
  ordinary questions in RQ4's setting, and may be negative; this is the case where more history
  can mislead.
- P4: stale answers are reported separately from other errors in every cell.

**Limitations stated in advance.** Synthetic slots and values; one reader; the turn labels make
order explicit, which is easier than real dialogue; no abstention-only (truly unanswerable) questions.
**Output:** `results/naacl/update_study.json` and `update_study_records.jsonl`, mode "x".

## Study G outcomes (appended 2026-12-17 AFTER the single run; predictions above unchanged)

Primary (pre-registered exact-match scoring), `results/naacl/update_study.json`, 4,400 records:
- **P1:** A current 88.5% (**fails** the >= 90% bar); B stale 89.0% (holds); C current 38.5% < A
  (holds); D abstain or other 94.0% (holds). With both facts shown, stale answers 28.0%.
- **P2 holds:** keep_all+dense exposes both facts for 99.8% of questions, recency(K=5)+dense 35.2%.
- **P3 holds, and the access term is negative:** on update questions, current-answer accuracy
  mixed -8.7 pp [-13.7, -4.0], access -17.2 [-21.7, -12.5], query awareness at matched access
  +8.5 [+4.3, +12.7]; on the same episodes without updates, access +35.8 [+31.7, +40.3].
- **P4:** stale answers reported per cell (update_study.json, outcome_stale).
Post hoc (written after the results; `update_study_posthoc.py`): many "other" answers repeat the
whole fact ("The query is queued."). Counting an answer by which of the two values it contains:
A 97.5%, B 99.0% stale, C 40.0% current vs 41.0% stale; G2 access -19.7 [-24.5, -14.7] vs +42.0
[+38.0, +46.0] without updates. The direction and the conclusions are unchanged.
