# Pre-specification L1: can a query-blind retention rule learn what will be asked?

Written 2026-12-13, before any code for this study existed and before any model was trained. Reported regardless of outcome. Changes go in dated amendments at the bottom, written before the results they affect are seen.

## Why
The committed results show where the headroom is. On LongMemEval at K = 50, the best query-blind rule (recency) retains every evidence turn for 6.4% of questions. A privileged rule that knows the question retains them for 100% (`results/extensions/longmemeval_stream_results.json`, `grid.50.*.oracle.retention`). On LoCoMo at K = 50 the gap is +53.4 pp (`future_oracle_results.json`).

Every rule tested so far uses only time (recency), chance (random) or repetition (frequency). None of them looks at what an item says. This study asks whether a rule that reads each item, but never the question, can learn from past histories which items tend to be asked about later.

## Facts about the data that shaped the design
These were checked on 2026-12-13, before this file was written. They describe the data only; no rule was run.
- **Population:** 470 non-abstention LongMemEval-S questions, each with its own stream of 396-616 turns (median 490).
- **Evidence turns:** 886 in total, a median of 2 per question and a maximum of 6.
- **Roles:** 832 of the 886 evidence turns are user turns and 54 are assistant turns. Across all turns, the roles are about evenly split (114,902 user, 116,704 assistant). A rule that simply prefers user turns could therefore do much better than recency without learning anything about content, so it is included as a baseline (B4).
- **Shared text:** 321 evidence turns also appear word for word in another question's stream, and 36 are evidence for more than one question.
  - Linking questions that share evidence text gives one component of 278 questions. A split that keeps linked questions together is therefore not possible.
  - Instead, leakage is handled at evaluation time (see "Test subsets").

## Data split (fixed now; written to a file before training)
- The 470 questions are split into train / validation / test = 282 / 94 / 94, stratified by `question_type`, using `random.Random(20261213)` within each type.
- The question ids of each part are written to `results/learned/longmemeval_split.json`, which is committed before any model is fit.
- LoCoMo (all 10 conversations, 1,122 questions) is used only as a transfer test. It is never used to fit or tune anything.

## Labels
- A turn in a training stream is labelled 1 if it is an evidence turn (`has_answer`) for that stream's question, and 0 otherwise.
- Labels come from the training split only.
- The validation split is used for model selection and for the kill test.
- The test split is touched once, at the end (Step 5 of the plan).

## Rules compared (every rule is query-blind: none receives the question or the evidence)
Baselines:
- B1 recency, B2 random, B3 frequency. These are the existing implementations (`study.retain`, `retention_ext.frequency_fast`), called exactly as in `longmemeval_stream_study.py`.
- B4 user-recency: keep the K most recent user turns. If fewer than K user turns exist, fill the remaining slots with the most recent assistant turns.

Learned rules: score each arriving turn and keep the K turns with the highest score.
- How the score is applied: the score of a turn never changes after it arrives, so "keep the K highest" is the same as the online rule "on arrival, evict the lowest-scoring item in the buffer". Ties are broken toward the more recent turn.
- L1 logistic regression:
  - Features: the cached all-mpnet-base-v2 embedding of the rendered turn (`data/longmemeval/mpnet_embeddings.npz`, 768-d), a role indicator, and log(1 + number of words).
  - Fit: `class_weight="balanced"`, with C chosen on validation from {0.01, 0.1, 1, 10}.
- L2 MLP:
  - Same features; one hidden layer of 256 units.
  - sklearn `MLPClassifier` with early stopping on a 10% slice of the training turns, seed 0.
  - The minority class is oversampled to balance the training turns.
- L3 hybrid:
  - Score = logit(L1 probability) + lambda * t / 100, where t is the turn's arrival index.
  - The arrival index is available online; the stream length is not used.
  - lambda is chosen on validation from {0, 0.01, 0.03, 0.1, 0.3, 1}.
- L4 LLM importance (secondary, no training):
  - A local model (`qwen3.5:9b` via Ollama, temperature 0) rates each turn: "How likely is it that this message will matter in a later conversation? Answer 1-10." It never sees a question.
  - Run on validation and test only.
  - If the full run cannot finish before Dec 22, L4 is reported as "not run", with the measured throughput.

Model selection uses the primary metric at K = 50 on validation, and nothing else.

## Metrics
- **Primary:** strict retention at K = 50, i.e. all evidence turns of the question are in the buffer. This is the same definition as the committed study.
- **Secondary:**
  - strict retention at K in {25, 100, 200};
  - any-evidence retention;
  - recall with the dense selector at matched access (k = 5);
  - per question type.
- **Headroom closed:** (retention(rule) − retention(best baseline)) / (1 − retention(best baseline)).
  - "Best baseline" is the best of B1-B4 on the same split and K. The privileged rule retains 100% on LongMemEval by construction, so the denominator is 1 minus the best baseline.
  - On LoCoMo, the denominator uses the committed future-oracle retention instead.
- **Uncertainty:**
  - LongMemEval: percentile bootstrap over questions, 2000 resamples, seed 20261213, paired for contrasts.
  - LoCoMo: bootstrap over the 10 conversations, as in the committed LoCoMo studies.

## Test subsets (leakage)
- **test-all:** all 94 test questions.
- **test-clean:** test questions none of whose evidence texts are evidence for any training question. Primary for the claim.
- **test-strict:** test questions none of whose evidence texts appear anywhere in a training stream.

All three are reported. If test-clean and test-all differ by more than 5 pp for the best rule, the paper says the gain partly reflects repeated text.

## Transfer to LoCoMo (fixed now)
- Turns are rendered "user: <text>" for scoring by the learned rules. Both LoCoMo speakers are people describing their own lives, which is the closest analogue of LongMemEval's user turns.
- Secondary analysis: the original "Speaker: text" rendering.
- Embeddings use the same model (all-mpnet-base-v2), normalized as in the cache.
- The rules are frozen exactly as selected on LongMemEval validation.

## Sanity checks (the run stops if any fails)
- B1-B3 on all 470 questions must reproduce the committed `grid.<K>.<rule>.oracle.retention` exactly at every K.
- No rule may receive the question text or the evidence ids. A unit test calls each rule with a stream only, and asserts that the rule's signature has no question or evidence argument.
- The split parts are disjoint and their union is the 470 questions.
- On a synthetic stream, the online "evict lowest" implementation and "top-K by score" give the same buffer.

## Predictions (fixed now)
- P1: B4 (user-recency) beats B1 (recency) on validation at K = 50. Reason: evidence turns are 94% user turns.
- P2 (the kill test, on validation at K = 50): at least one of L1-L3 closes at least 10% of the headroom over the best baseline, with the paired bootstrap 95% lower bound for (rule − best baseline) above 0.
  - If P2 fails, the learned-retention line of work stops, and the result is reported as a negative finding.
- P3: on test-clean, the selected rule closes at least 20% of the headroom at K = 50.
- P4: transfer to LoCoMo is weaker than in-domain. The selected rule closes less of the LoCoMo headroom than of the LongMemEval test headroom, but it still beats the best LoCoMo baseline at K = 50.
- No prediction is made about L2 versus L1, or about L4.

## What would change the conclusion
- If the best rule's gain disappears on test-clean, the gain came from memorized repeated text, and the paper says so.
- If the learned rules beat recency but not user-recency, then what is learned is "keep what the user says". That is reported as the finding, not as a learned-usefulness result.

## Output
- `results/learned/longmemeval_split.json`
- `results/learned/learned_retention_validation.json`
- `results/learned/learned_retention_test.json`, opened with mode "x", written once.
- Code: `neurips_experiments/learned_retention.py` (rules) and `neurips_experiments/learned_retention_study.py` (runs). `study.py` is imported and not edited.
