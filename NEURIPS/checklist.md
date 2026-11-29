# CHECKLIST.md — Memory Selection for LLM Agents

## NeurIPS 2026 PALM — 4-Page / 3-Hour Submission Sprint

# GOAL

Turn the existing memory-selection project into a scientifically defensible **4-page PALM workshop short paper** within 3 hours.

The paper should NOT be framed as:

> "We tried several memory heuristics."

The scientific framing should be:

> **How should an LLM agent select which memories to retain or retrieve when its memory budget is constrained?**

More specifically:

> **Which memory-selection strategies remain effective as relevant information becomes older, memory capacity shrinks, and distractors increase?**

If the learned/contextual-bandit policy is actually implemented and validated, an optional stronger question is:

> **Can a learned memory-selection policy outperform fixed selection strategies across changing memory conditions?**

BUT:

**Do not make the learned/RL policy the central contribution unless the code and results actually support it.**

The safest paper given the current evidence is:

> **A controlled empirical evaluation of memory-selection strategies under constrained capacity, temporal delay, and distractor density.**

---

# 0. NON-NEGOTIABLE SCIENTIFIC RULES

Before doing anything:

* [ ] Read `CLAUDE.md` completely.
* [ ] Follow its scientific standards.
* [ ] Never fabricate an experiment.
* [ ] Never fabricate a result.
* [ ] Never fabricate a confidence interval.
* [ ] Never invent a citation.
* [ ] Never describe an unvalidated learned policy as successful.
* [ ] Never call the approach "reinforcement learning" merely because a contextual-bandit class exists in the repository.
* [ ] Verify whether the learned policy was actually trained and evaluated.
* [ ] Distinguish **memory retention/selection** from **memory retrieval**.
* [ ] Distinguish **retrieval quality** from **downstream QA accuracy**.
* [ ] Do not claim long-term memory if experiments only cover controlled streaming episodes.
* [ ] Do not claim SQuAD generalization from 10 examples.
* [ ] Do not call 10/10 SQuAD examples statistically meaningful generalization evidence.
* [ ] Treat SQuAD 10/10 as a **sanity check only** unless expanded.
* [ ] Do not call Jaccard similarity an "embedding" method if the actual code uses Jaccard/string/set similarity rather than vector embeddings.
* [ ] Inspect the implementation and name the method accurately.
* [ ] Do not use "semantic embedding retrieval" unless actual learned/vector embeddings are used.
* [ ] Do not claim statistical significance unless it is computed correctly.
* [ ] Every paper number must map to an output/result file.
* [ ] Negative results must remain visible.
* [ ] Maintain PALM double-blind anonymity.

---

# 1. HARD 3-HOUR TIME BUDGET

Follow this schedule strictly.

```text
00:00–00:20   Repository + scientific validity audit
00:20–00:35   Lock RQs, hypotheses, terminology
00:35–01:20   Run ONE highest-value experiment/control
01:20–01:40   Statistical + error analysis
01:40–02:25   Write 4-page paper
02:25–02:40   Figure/table + citation/claim audit
02:40–03:00   Anonymous PDF + OpenReview submission
```

Hard rules:

* [ ] At T−80 minutes: no architecture changes.
* [ ] At T−60 minutes: stop all optional experiments.
* [ ] At T−40 minutes: paper must compile.
* [ ] At T−20 minutes: submission operations only.

Do not miss the deadline because an experiment is still running.

---

# 2. FIRST TASK — DETERMINE WHAT THE PROJECT ACTUALLY DOES

Before writing the paper, inspect the repository and produce:

```text
research_audit.md
```

Answer each question with file/function/result evidence.

## Memory representation

* [ ] What exactly is one "memory"?
* [ ] Is it a fact, QA pair, event, text chunk, key-value object, or something else?
* [ ] How is relevance represented?
* [ ] How is memory capacity enforced?
* [ ] Is K number of memories/facts?
* [ ] What happens when capacity is exceeded?

## Selection vs retrieval

Determine whether each method chooses:

1. memories to **retain/write**, or
2. memories to **retrieve at query time**, or
3. both.

This distinction MUST be correct in the paper.

For each baseline create:

| Method         | Write/retain policy | Retrieval policy | Query-aware? | Learned? |
| -------------- | ------------------- | ---------------- | ------------ | -------- |
| Random         |                     |                  |              |          |
| Recency        |                     |                  |              |          |
| Frequency      |                     |                  |              |          |
| Heuristic      |                     |                  |              |          |
| Similarity     |                     |                  |              |          |
| Learned policy |                     |                  |              |          |

Do not proceed until this is understood.

---

# 3. CRITICAL TERMINOLOGY AUDIT

## 3.1 "Embedding" baseline

Inspect implementation.

Current project description calls the strongest baseline:

> EmbeddingSimilarityBaseline

but also describes it as:

> Jaccard similarity.

Those are NOT automatically the same thing.

Verify:

* [ ] Does code call a neural embedding model?
* [ ] Are dense vectors generated?
* [ ] Is cosine similarity used?

If NO:

rename in paper to something accurate, such as:

> query-similarity selection

or:

> lexical/Jaccard similarity

Do NOT write:

> embedding-based retrieval

unless actual embeddings are used.

This is high priority because an ML reviewer will notice immediately.

---

## 3.2 "RL" / contextual bandit

Inspect:

```text
agent/policy.py
```

Determine:

* [ ] Does contextual-bandit policy exist?
* [ ] Is it actually trained?
* [ ] What is context?
* [ ] What is action?
* [ ] What is reward?
* [ ] What gets updated?
* [ ] How many training episodes?
* [ ] Is evaluation held out from training?
* [ ] Are results saved?
* [ ] Is it better than fixed baselines?

Create:

```text
learned_policy_audit.md
```

with:

```text
implemented:
trained:
evaluation dataset:
training episodes:
test episodes:
reward:
features:
result:
baseline comparison:
safe claim:
```

### Decision

IF learned policy has clean held-out results:

> include it.

IF learned policy exists but is not adequately evaluated:

> exclude it from headline results.

IF it does not outperform simple similarity:

> report that honestly.

A simple strategy beating a learned policy is scientifically interesting.

---

# 4. LOCK THE PAPER'S SCIENTIFIC QUESTION

Use at most **three RQs**.

## RQ1 — Selection strategy

> **Which memory-selection strategies best preserve task-relevant information under a fixed memory budget?**

### H1

Query-aware selection should outperform query-independent recency/frequency strategies when relevant information competes with distractors.

### Competing explanation

The synthetic task may structurally favor lexical/query overlap, making similarity retrieval artificially strong.

### Falsifier

Similarity-based selection loses its advantage when:

* query wording changes,
* semantic relevance does not share surface words,
* or distractors have high lexical overlap.

---

# 5. RQ2 — Memory pressure

> **How does selection performance change as memory capacity, temporal delay, and distractor density vary?**

### H1

Query-independent strategies should degrade more severely as:

* K decreases,
* relevant memories become older,
* distractor density increases.

### Primary factors

* memory budget K
* delay
* distractor density

### Primary metric

Downstream task accuracy.

If available also measure:

> relevant-memory Recall@K.

---

# 6. RQ3 — Learned policy

## ONLY if code/results support it

> **Can an adaptive learned selector outperform fixed memory-selection strategies across changing environments?**

### H1

A learned policy combining signals such as relevance, frequency, recency, and type may adapt better across heterogeneous conditions.

### Strong baseline

The strongest simple similarity method.

NOT recency.

The learned policy must beat the **best credible baseline**, not merely weak baselines.

### Falsifier

If learned policy does not reliably outperform the similarity baseline:

> Do NOT claim learning improves selection.

Instead conclude:

> Simple query-aware similarity remains difficult to outperform in this controlled setting.

That is a valid result.

---

# 7. BUILD CLAIM → EVIDENCE MAP

Before writing manuscript prose create:

```text
claim_evidence_map.md
```

Use:

| Candidate claim               | Script | Result file |  N | Verified? | Safe wording      |
| ----------------------------- | ------ | ----------- | -: | --------- | ----------------- |
| Similarity = 82.5%            |        |             |    |           |                   |
| Heuristic = 66.5%             |        |             |    |           |                   |
| Frequency = 53.0%             |        |             |    |           |                   |
| Recency = 48.5%               |        |             |    |           |                   |
| Random = 43.0%                |        |             |    |           |                   |
| Similarity robust K=5/10/20   |        |             |    |           |                   |
| Delay affects strategy X      |        |             |    |           |                   |
| Distractors affect strategy X |        |             |    |           |                   |
| Learned policy beats baseline |        |             |    |           |                   |
| SQuAD 10/10                   |        |             | 10 |           | sanity check only |

No paper claim without a row here.

---

# 8. VERIFY THE EXISTING BASELINE RESULTS

Run the baseline comparison if runtime is short enough.

Expected comparison:

```text
Random
Recency
Frequency
Heuristic
Similarity
```

Verify:

* [ ] exactly 100 episodes per baseline, if that is still true.
* [ ] same episodes across methods if possible.
* [ ] same K.
* [ ] same random seed or matched episode set.
* [ ] same QA evaluation.
* [ ] no method gets extra information.
* [ ] no data leakage.
* [ ] results reproduce approximately.

Save:

```text
results/final_baseline_results.json
```

Never rely solely on README numbers.

---

# 9. HIGHEST-VALUE NEW EXPERIMENT

## PRIORITY A — ORACLE + LOWER/UPPER BOUNDS

This is probably the single most useful experiment to add for PALM.

Add if implementation is trivial:

### No-memory baseline

Agent receives no retained memories.

Question:

> How much task performance requires memory at all?

---

### Random baseline

Already available.

Provides simple negative control.

---

### Oracle-memory baseline

When answering a question, provide the known relevant memory/fact if the synthetic generator identifies it.

This estimates:

> performance when memory selection succeeds perfectly.

Call this:

> Oracle retrieval/selection upper bound

NOT absolute theoretical upper bound if the LLM can still answer incorrectly.

---

### Full-context baseline

If cheap and context fits:

Give agent all generated facts.

This asks:

> Is failure caused by selection, or can the answer model still fail even when evidence is available?

---

## Desired comparison

| Method                 | Accuracy |
| ---------------------- | -------: |
| No memory              |          |
| Random                 |          |
| Recency                |          |
| Frequency              |          |
| Heuristic              |          |
| Similarity             |          |
| Learned policy*        |          |
| Full context           |          |
| Oracle relevant memory |          |

`*` only if valid.

This table would substantially strengthen the short paper.

---

# 10. SECOND-HIGHEST-VALUE EXPERIMENT

## PRIORITY B — RETRIEVAL QUALITY VS TASK ACCURACY

If synthetic data identifies which memory contains the answer, add:

### Recall@K

$$
Recall@K =
\frac{
\text{queries where relevant memory appears among selected K}
}{
\text{queries}
}
$$

For each strategy report:

* selection Recall@K
* downstream QA accuracy

This separates:

```text
MEMORY SELECTION FAILURE
```

from:

```text
LLM ANSWERING FAILURE
```

That is scientifically important.

Potential result:

> Method retrieves the relevant memory but the LLM still answers incorrectly.

or:

> Most downstream errors originate in memory selection.

Both are useful.

If this requires major refactoring:

SKIP.

---

# 11. THIRD-HIGHEST-VALUE ANALYSIS

## EXISTING BUDGET SCALING

Use existing:

```text
K = 5, 10, 20
```

But verify actual raw results.

For each method:

* [ ] accuracy at K=5
* [ ] accuracy at K=10
* [ ] accuracy at K=20
* [ ] N
* [ ] uncertainty if available

Do NOT merely write:

> robust across memory budgets.

Quantify the pattern.

Better:

> Similarity selection ranged from X–Y% across K={5,10,20}, whereas recency ranged from A–B%.

Only if verified.

---

# 12. DISTRACTOR-DENSITY EXPERIMENT

The repository already reports ablations over distractor density.

Verify and surface this if clean.

Question:

> How does irrelevant-memory pressure affect each strategy?

Prefer controlled settings such as:

```text
low distractors
medium distractors
high distractors
```

or the actual numerical values used by code.

Measure:

* retrieval Recall@K if available
* downstream accuracy

Scientific interpretation:

> Query-independent memory policies may fail because relevant facts are displaced by irrelevant but recent/frequent items.

Do not make this explanation unless the data supports it.

---

# 13. TEMPORAL DELAY EXPERIMENT

Existing code reportedly varies delay length.

Use it if already working.

Question:

> What happens when relevant information occurred further in the past?

This is highly relevant to PALM.

Compare:

```text
short delay
medium delay
long delay
```

Expected pattern:

* Recency should deteriorate with longer delay.
* Query-aware selection may remain more stable.

But do NOT assume this.

Run/inspect result.

If observed, this is a strong paper result.

---

# 14. PALM-SPECIFIC UPDATE/CONTRADICTION TEST

## OPTIONAL — ONLY IF <15 MINUTES

PALM cares about memory updating and stale/contradictory information.

If trivial with existing environment, add a tiny controlled test:

```text
memory 1: Alice lives in Boston.
later memory: Alice moved to Seattle.
question: Where does Alice live now?
```

Test whether selector retrieves:

* stale memory,
* updated memory,
* both.

Another:

```text
fact 1: project deadline = Monday
fact 2: deadline changed to Friday
```

Metric:

> latest-valid-memory accuracy.

This would materially improve PALM fit.

BUT:

* [ ] Do not implement a large benchmark.
* [ ] Do not sacrifice paper completion for this.
* [ ] Call it a preliminary stress test if N is small.

---

# 15. DO NOT BUILD TONIGHT

Do NOT spend time on:

* [ ] neural memory architecture
* [ ] vector database migration
* [ ] new LLM backend
* [ ] full reinforcement-learning system
* [ ] PPO/DQN
* [ ] new SQuAD benchmark pipeline
* [ ] large external benchmark
* [ ] cross-session user simulation
* [ ] memory summarization model
* [ ] memory consolidation
* [ ] forgetting neural network
* [ ] large hyperparameter sweep
* [ ] many model families
* [ ] major code refactor
* [ ] elaborate UI/dashboard

The project already has enough machinery for a short paper.

---

# 16. CODE CHANGES — HIGH PRIORITY

Claude Code should focus on instrumentation and reproducibility.

## 16.1 Unified experiment config

Ensure each final experiment records:

```text
dataset
num_episodes
seed
memory_budget
delay
distractor_density
selection_method
LLM/model
generation parameters
timestamp
```

Save with results.

---

## 16.2 Deterministic seeds

Set and record:

* Python random seed
* NumPy seed
* framework seed if relevant

Do not claim deterministic LLM API behavior unless actually deterministic.

---

## 16.3 Matched episodes

All baselines should ideally run on the SAME generated episode set.

Do not compare:

```text
recency on random dataset A
vs
similarity on random dataset B
```

if avoidable.

Generate episode set once.

Reuse across methods.

---

# 17. CODE CHANGE — SAVE PER-EPISODE RESULTS

Do not save only mean accuracy.

For each episode save:

```text
episode_id
query
relevant_memory_id
selected_memory_ids
selection_method
K
delay
distractor_density
prediction
gold_answer
correct
```

If learned policy:

```text
policy_score/action
reward
```

This enables:

* confidence intervals
* paired comparisons
* error analysis
* Recall@K

without rerunning expensive LLM calls.

---

# 18. CODE CHANGE — ASSERTIONS

Add cheap correctness assertions:

* [ ] selected memories <= K
* [ ] memory IDs are valid
* [ ] relevant-memory ID exists
* [ ] episode IDs unique
* [ ] answer key nonempty
* [ ] method labels correct
* [ ] memory store reset between episodes if intended
* [ ] no previous episode state leakage
* [ ] test examples not used to fit learned policy

For learned policy:

* [ ] train/test separation verified programmatically.

---

# 19. CODE CHANGE — ERROR ANALYSIS OUTPUT

Automatically save:

```text
results/error_cases.json
```

Include:

* relevant memory
* selected memories
* question
* model answer
* gold answer
* method
* correct/incorrect

Inspect at least:

* 5 similarity failures
* 5 recency failures
* learned-policy failures if included

Ask:

> Is failure caused by selection or answering?

---

# 20. STATISTICAL ANALYSIS

If 100 matched episodes exist:

prefer paired evaluation.

At minimum report:

* accuracy
* N
* bootstrap 95% CI if cheap

For paired methods, optionally:

* paired bootstrap difference
* McNemar test if assumptions/implementation are correct

Do NOT add statistical tests merely to sound rigorous.

Primary emphasis:

> effect size + uncertainty.

---

# 21. SQuAD CLAIM — DOWNGRADE CURRENT WORDING

Current result:

```text
10/10 examples correct
```

This is too small to support:

> confirms generalization to real-world QA.

Do NOT write that.

Use:

> As a small implementation sanity check, the strongest selector answered 10/10 sampled SQuAD examples correctly.

Better still:

If running 50–100 SQuAD examples is easy and reliable:

* [ ] expand it.

If not:

* [ ] keep 10 examples.
* [ ] clearly label it a sanity check.
* [ ] do not use it as a major contribution.

---

# 22. FOUR-PAGE PAPER STORY

The entire paper should communicate ONE story:

```text
PROBLEM

LLM agents cannot retain every observation indefinitely.
Under a bounded memory budget, they must decide which information
to preserve or surface.


QUESTION

Which simple or learned memory-selection strategies preserve
task-relevant information most effectively as memory pressure,
temporal delay, and distractor density increase?


METHOD

We study this question in a controlled streaming-QA environment.

An agent observes a sequence containing relevant facts and distractors,
retains/selects at most K memories, and later answers questions using
the retained information.

We compare:
random
recency
frequency
heuristic
query-similarity
[learned policy only if valid]


EXPERIMENTS

1. baseline comparison
2. memory-budget scaling
3. delay / distractor stress tests
4. optional oracle/full-context bounds
5. optional learned policy


RESULT

Query-aware similarity substantially outperforms query-independent
strategies under the tested conditions.

[Add exact verified numbers.]

Its advantage persists under tested memory budgets
[ONLY if verified quantitatively].


INTERPRETATION

Memory-selection policy materially affects downstream agent performance,
and simple query-aware approaches provide strong baselines that learned
memory policies must beat.


LIMIT

The evaluation uses primarily synthetic streaming QA;
the small SQuAD experiment is a sanity check rather than broad evidence
of real-world generalization.
```

---

# 23. TITLE

Safest strong title:

> **What Should an Agent Remember? Evaluating Memory Selection Under Capacity and Distractor Constraints**

Alternative:

> **Evaluating Memory Selection Policies for Resource-Constrained LLM Agents**

If learned policy is validated:

> **Learning What to Remember: Adaptive Memory Selection for Resource-Constrained LLM Agents**

Do NOT use the last title unless learned policy is genuinely a main validated contribution.

My default recommendation:

> **What Should an Agent Remember? Evaluating Memory Selection Under Capacity and Distractor Constraints**

---

# 24. ABSTRACT — 6 SENTENCES MAXIMUM

Structure:

### 1. Problem

> Long-running LLM agents cannot indefinitely retain every observation and must select which information remains available under bounded memory.

### 2. Gap

> Despite growing interest in agent memory, the behavior of simple memory-selection policies under controlled capacity, temporal delay, and distractor pressure remains insufficiently characterized.

Do not claim this gap without related-work support; soften if necessary.

### 3. Method

> We evaluate memory-selection strategies in a streaming QA environment where agents observe relevant facts mixed with distractors and answer later queries using a bounded memory of K items.

### 4. Baselines

Mention:

> random, recency, frequency, heuristic, query-similarity, and learned policy if valid.

### 5. Results

Use verified quantitative results.

Example:

> On 100 synthetic episodes, query-similarity selection achieved X%, compared with Y% for heuristic, Z% for recency, ...

### 6. Implication

> These results establish strong simple baselines for adaptive agent-memory methods and show that memory-selection policy can substantially affect downstream task success under constrained capacity.

Scope to tested environment.

---

# 25. INTRODUCTION — ~0.6 PAGE

Use only 3–4 paragraphs.

## Paragraph 1 — Motivation

Persistent agents experience more information than fits in bounded memory/context.

Therefore:

```text
memory capacity < observation history
```

creates a selection problem.

---

## Paragraph 2 — Scientific question

The question is NOT:

> Can an LLM remember things?

It is:

> Which information should remain available when not everything can be retained?

Different policies encode different assumptions:

* recency → recent information matters
* frequency → repeated information matters
* similarity → query relevance matters
* learned selection → optimal importance may depend on context

---

## Paragraph 3 — Experimental approach

Explain controlled streaming QA.

State manipulated factors:

* K
* delay
* distractors

---

## Paragraph 4 — Findings/contributions

Three bullets maximum.

Suggested contributions:

1. Controlled evaluation framework for memory selection under bounded capacity.
2. Comparison of simple memory policies across capacity, temporal delay, and distractor pressure.
3. Empirical evidence identifying when query-aware selection outperforms recency/frequency/heuristic strategies.

If learned policy is strong:

replace/add:

> Evaluation of an adaptive memory-selection policy against strong fixed baselines.

---

# 26. RELATED WORK — ~0.4 PAGE MAXIMUM

Because paper is only 4 pages, keep this compact.

Organize around:

### Agent memory

Work on persistent memory systems for LLM agents.

### Retrieval

Semantic/query-based retrieval and retrieval-augmented generation.

### Memory management

Methods deciding what to:

* store,
* retrieve,
* forget,
* consolidate.

### Learned memory policies

Adaptive/learned selection if relevant.

For every citation:

* [ ] source exists
* [ ] claim verified
* [ ] no hallucinated citation
* [ ] no excessive literature survey

Connect explicitly to PALM:

> The paper focuses on the **selection/evaluation layer** of agent memory rather than proposing a general long-term memory architecture.

---

# 27. METHODS — ~0.8 PAGE

Must answer:

### Environment

* synthetic streaming QA generation
* episode structure
* relevant facts
* distractors
* query generation
* delay definition

### Memory

* capacity K
* write/update process
* when selection occurs

### Policies

Define each succinctly.

#### Random

Randomly select K memories.

#### Recency

Keep/select most recent K.

#### Frequency

Prioritize most frequently referenced memories.

#### Heuristic

Precisely state type-based rule.

#### Query similarity

Precisely state actual similarity algorithm.

DO NOT call it embedding if it is Jaccard.

#### Learned policy

Only if validated.

Specify:

* state/context
* action
* reward
* learning algorithm
* training/evaluation split

### Metrics

Primary:

> downstream QA accuracy.

If available:

> relevant-memory Recall@K.

---

# 28. RESULTS — ~1.2 PAGES

Organize by RQ.

## 4.1 Which selection strategy performs best?

Main baseline table.

Use existing verified values.

---

## 4.2 What happens as memory becomes constrained?

K={5,10,20}.

One compact figure.

---

## 4.3 What happens with delay/distractors?

Choose the CLEANER of:

* delay
* distractor density

if space is tight.

Do not cram both if results are noisy.

---

## 4.4 What explains remaining failures?

2–3 sentence error analysis.

Example:

> Similarity selection fails when distractors share query vocabulary with the relevant fact...

ONLY if observed.

---

# 29. IDEAL SINGLE MAIN FIGURE

For a 4-page paper, use ONE high-information figure.

Preferred:

```text
x-axis = memory budget K
y-axis = QA accuracy
line = each memory strategy
```

Include:

* Random
* Recency
* Frequency
* Heuristic
* Similarity
* Learned only if meaningful

This directly communicates:

> robustness under memory pressure.

If figure becomes unreadable:

use top 4 methods.

---

# 30. IDEAL MAIN TABLE

| Strategy   | Accuracy ↑ | Recall@K ↑ | Query-aware? | Learned? |
| ---------- | ---------: | ---------: | ------------ | -------- |
| Random     |            |            | No           | No       |
| Recency    |            |            | No           | No       |
| Frequency  |            |            | No           | No       |
| Heuristic  |            |            | Maybe        | No       |
| Similarity |            |            | Yes          | No       |
| Learned*   |            |            |              | Yes      |

Do not include Recall@K if not computed.

---

# 31. IMPORTANT RESULT INTERPRETATION

Current results appear to show a surprising fact:

> **A simple query-aware similarity baseline is very strong.**

Do not hide this because it makes the learned-policy contribution harder.

This can BE the scientific contribution.

Potential conclusion:

> Under our controlled streaming-QA conditions, query relevance is substantially more predictive of useful memory than recency or usage frequency.

Then:

> Any learned memory-selection policy should be compared against this strong query-aware baseline rather than only random or recency policies.

That is a useful PALM result.

---

# 32. IF LEARNED POLICY LOSES TO SIMILARITY

Do NOT panic.

Do NOT tune until it wins.

Write:

> The learned policy did not outperform query-similarity selection under the tested conditions.

Then investigate minimally:

* data scale insufficient?
* feature set weak?
* environment stationary/simple?
* reward sparse?
* similarity nearly solves task?

This becomes:

> Simple baselines remain difficult to beat.

This is scientifically credible.

---

# 33. IF LEARNED POLICY WINS

Before claiming superiority verify:

* [ ] held-out episodes
* [ ] no train/test leakage
* [ ] same K
* [ ] same LLM
* [ ] same dataset distribution
* [ ] multiple seeds if feasible
* [ ] effect > uncertainty
* [ ] best simple baseline used

Only then say:

> learned selector improved over the strongest fixed baseline under tested conditions.

Not:

> RL solves agent memory.

---

# 34. FAILURE TAXONOMY

Use memory-specific categories.

### F1 — Relevant-memory eviction

The fact needed later is removed before query time.

### F2 — Distractor selection

An irrelevant item occupies capacity that could hold relevant information.

### F3 — Recency bias

Recent irrelevant information displaces older relevant information.

### F4 — Frequency bias

Repeated but query-irrelevant memories dominate selection.

### F5 — Similarity confusion

Lexically/semantically similar distractor outranks true relevant memory.

### F6 — Retrieval-success / answer-failure

Correct evidence is present, but answer generation is wrong.

### F7 — Stale-memory error

Outdated information is retained instead of later valid information.

Only include categories supported by observed examples.

---

# 35. LIMITATIONS — REQUIRED

Include explicit limitations.

At least:

* synthetic environment is simplified
* primarily single-fact/QA memory setting if true
* limited episode count
* small SQuAD sanity sample
* no long-running real user interaction
* no cross-session personalized memory
* no memory summarization/consolidation
* limited model/provider evaluation
* similarity task may favor query-overlap methods
* downstream accuracy conflates retrieval and generation unless Recall@K is measured

Do not write limitations defensively.

---

# 36. DO NOT OVERCLAIM "LONG-TERM MEMORY"

PALM's theme includes long-term memory.

Your experiment is better described as:

> **bounded persistent memory over streaming interactions**

or:

> **memory selection under delayed retrieval**

Unless episodes truly represent long-horizon persistent interaction, avoid:

> long-term memory solved.

Potential wording:

> We study a controlled primitive underlying long-term agent memory: selecting which observations remain available under bounded capacity.

This is scientifically defensible and strongly aligned with PALM.

---

# 37. PAPER LENGTH BUDGET — EXACTLY 4 PAGES

Approximate allocation:

```text
Title + abstract          0.35 page
Introduction             0.60 page
Related work             0.35 page
Method                    0.80 page
Results                   1.30 page
Discussion/limitations    0.45 page
Conclusion                0.15 page
                         ----------
                         ~4 pages
```

References excluded according to PALM rules.

Avoid:

* long architecture exposition
* screenshots
* pseudocode unless essential
* broad literature review
* verbose implementation details

Move reproducibility details to supplement if allowed.

---

# 38. CLAIM-LANGUAGE AUDIT

Search final manuscript for:

```text
proves
demonstrates
generalizes
optimal
best
state-of-the-art
long-term
semantic
embedding
RL
reinforcement learning
robust
significant
real-world
adaptive
```

For each:

* [ ] Is it literally supported?
* [ ] Is scope correct?
* [ ] Is terminology correct?

Especially inspect:

### "Embedding"

Must match code.

### "RL"

Must match algorithm/training.

### "Generalizes"

10 SQuAD cases do not establish broad generalization.

### "Robust"

K=5,10,20 supports robustness only over those tested budgets.

---

# 39. DOUBLE-BLIND ANONYMIZATION — CRITICAL

The current GitHub repository is PUBLIC and identifies the author.

DO NOT link it in anonymous submission.

Remove:

* [ ] GitHub URL
* [ ] username `TheClassicTechno`
* [ ] Juli/Julia Huang
* [ ] personal-project wording
* [ ] commit URLs
* [ ] acknowledgements
* [ ] identity in PDF metadata

If code supplement is submitted:

create an anonymized package containing only necessary code.

Check:

```text
git remote
README
pyproject/setup metadata
absolute paths
comments
author headers
generated figures
```

for identity.

Do not submit a ZIP containing `.git/`.

---

# 40. FINAL NUMERICAL AUDIT

Before writing final PDF, verify:

* [ ] 82.5% similarity result
* [ ] 66.5% heuristic
* [ ] 53.0% frequency
* [ ] 48.5% recency
* [ ] 43.0% random
* [ ] N=100 or correct N
* [ ] K=5 result
* [ ] K=10 result
* [ ] K=20 result
* [ ] delay results
* [ ] distractor results
* [ ] learned-policy result if used
* [ ] SQuAD N=10
* [ ] SQuAD 10/10 result if still true

For every value record:

```text
CLAIM:
SCRIPT:
RAW RESULT:
N:
SEED:
VERIFIED:
```

If uncertain:

REMOVE IT.

---

# 41. FINAL REVIEWER SIMULATION

Act as a skeptical PALM reviewer.

Ask:

### Fit

* [ ] Is the paper fundamentally about memory?

### Question

* [ ] Is the scientific question clear?

### Novelty

* [ ] Is this more than "similarity beats FIFO"?

### Baselines

* [ ] Is random included?
* [ ] Is strongest query-aware baseline included?
* [ ] Is learned method compared to strongest baseline?

### Evaluation

* [ ] Does accuracy isolate memory quality?
* [ ] Is Recall@K available?

### Environment

* [ ] Does synthetic generator favor similarity?

### Generalization

* [ ] Is SQuAD overclaimed?

### Statistics

* [ ] Is N reported?
* [ ] Is uncertainty included or limitations clear?

### PALM relevance

* [ ] Does paper explain why bounded selection matters for persistent agent memory?

### Reproducibility

* [ ] Could someone rerun the experiment?

Write:

```text
TOP REJECTION RISK 1:
TOP REJECTION RISK 2:
TOP REJECTION RISK 3:
```

Fix only high-value problems.

---

# 42. MOST LIKELY REVIEWER CRITICISMS

Assume these unless disproven.

## Criticism 1

> The task is synthetic and may trivially favor query similarity.

Response:

* show distractor/delay analysis
* acknowledge task structure
* treat SQuAD as sanity check
* avoid broad claims

---

## Criticism 2

> Downstream accuracy does not reveal whether failures come from memory selection or answer generation.

Best fix:

> add Recall@K if cheap.

Otherwise state limitation explicitly.

---

## Criticism 3

> Why use a learned policy if simple similarity already performs best?

Answer empirically.

Do not force learned policy to be the hero.

A legitimate conclusion is:

> Strong simple retrieval baselines should be mandatory when evaluating learned memory-management policies.

That could actually be an interesting PALM takeaway.

---

# 43. FINAL OPENREVIEW CHECK

### PDF

* [ ] exactly <=4 content pages
* [ ] NeurIPS 2026 format
* [ ] anonymous
* [ ] no GitHub identification
* [ ] references compile
* [ ] figures readable
* [ ] no TODO/FIXME
* [ ] no unsupported claims
* [ ] correct numbers

### OpenReview

* [ ] Title
* [ ] Authors entered in FORM
* [ ] Keywords
* [ ] TL;DR
* [ ] Abstract
* [ ] PDF
* [ ] Short paper selected
* [ ] Reciprocal reviewer selected
* [ ] Reviewer agreement
* [ ] Data release
* [ ] License
* [ ] final PDF verified after upload

---

# 44. TL;DR CANDIDATE

Only after final results are verified:

> **We evaluate how memory-selection strategies behave under bounded capacity, temporal delay, and distractor pressure, finding that query-aware selection substantially outperforms recency- and frequency-based policies in a controlled streaming-QA environment.**

If learned policy wins legitimately, update accordingly.

---

# 45. MINIMUM DEFENSIBLE PAPER IF TIME COLLAPSES

MUST HAVE:

* [ ] 4-page anonymous NeurIPS paper
* [ ] correct memory-selection framing
* [ ] five baseline results
* [ ] K scaling result
* [ ] clear synthetic environment
* [ ] accurate method definitions
* [ ] no "embedding" terminology error
* [ ] no unsupported RL claim
* [ ] limitations
* [ ] strong PALM motivation
* [ ] final numbers verified

HIGH VALUE:

ONE of:

* [ ] Oracle/full-context controls
* [ ] Recall@K
* [ ] delay analysis
* [ ] distractor analysis
* [ ] valid learned-policy comparison

Do not require all of them.

---

# 46. PRIORITY ORDER FOR THE NEXT 3 HOURS

If Claude must choose, follow EXACTLY:

## Priority 1 — correctness

Audit terminology + results.

Especially:

```text
"embedding" vs Jaccard
"RL" vs actual implemented learned policy
```

## Priority 2 — scientific framing

Make paper about:

> selection under bounded persistent memory.

## Priority 3 — one decisive experiment

Prefer:

> oracle/full-context bounds

OR:

> Recall@K

depending on implementation cost.

## Priority 4 — exploit existing ablations

Use K, delay, distractors.

Do not generate unnecessary new experiments.

## Priority 5 — write paper

Finish 4-page manuscript.

## Priority 6 — anonymize + submit

Never sacrifice submission for polishing.

---

# 47. FINAL PAPER THESIS

The strongest defensible thesis is probably:

> **Memory-selection strategy materially affects downstream performance in memory-constrained LLM agents. In our controlled streaming-QA environment, query-aware similarity substantially outperforms recency, frequency, random, and type-based strategies and remains comparatively stable under tested memory budgets, establishing a strong baseline for future learned memory-management policies.**

Only include each clause after verification.

If the learned policy beats similarity robustly, revise thesis.

If not:

do NOT weaken the paper by pretending it does.

A simple result supported by clean controls is stronger than an overstated RL story.

---

# 48. FINAL PRINCIPLE

Do not ask:

> "How do we make this look like sophisticated RL?"

Ask:

> **"What does this experiment actually teach us about which memories an agent should keep?"**

The PALM contribution should be:

```text
bounded agent memory
+
controlled selection policies
+
strong simple baselines
+
memory-pressure stress tests
+
honest evaluation
```

not:

```text
large architecture
+
unverified RL
+
overclaimed generalization
+
rushed complexity
```

With only 3 hours:

> **clarity + strong baseline + one discriminating control + accurate claims**

wins.
