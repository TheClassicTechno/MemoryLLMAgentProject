# What Should an Agent Remember? Disentangling Retention from Retrieval in Bounded-Memory Evaluation

Juli Huang (sole author), Stanford University · **Paper:** [arXiv:2610.00366](https://arxiv.org/abs/2610.00366)

> **Where the paper's code is.** The code, result files and tests for the paper are on the
> [`related-work-2026`](https://github.com/TheClassicTechno/MemoryLLMAgentProject/tree/related-work-2026)
> branch. That branch's README has setup, dataset paths, one command per study, and a map from every
> number in the paper to the result file it comes from. The `main` branch still holds the original
> prototype described [below](#original-prototype-on-this-branch), which the paper does not use.

## Research question

An LLM agent that runs for a long time sees more text than it can keep, so it makes two different
decisions:

- **Retention:** when something new arrives, what goes into limited memory? This happens before any
  question is asked, so it cannot use the question.
- **Selection** (retrieval): when a question arrives, which stored items are shown to the model? This
  can use the question.

Memory benchmarks usually report one end-to-end number. That number cannot say which decision helped,
and it can hide an unfair comparison, such as one method searching the whole history while another sees
only a small buffer.

**Latest (Dec 2026):** added the LongMemEval replication, the future-oracle headroom analysis,
BM25 and cross-encoder selection rules, and derived-memory studies (released summaries and a notes
summarizer). All are on the `related-work-2026` branch, with predictions pre-registered before each run.

## Method

A streaming-recall benchmark crosses 5 retention rules with 5 selection rules and scores every
combination on the same 300 seeded episodes. Because what the model is shown is a subset of what was
kept, required-fact recall can never exceed the retention rate, and the tests check this invariant.
The same grid is repeated on real text (SQuAD) and on long conversations (LongMemEval, LoCoMo).

## Main results

- **With access held fixed,** query-aware selection improves required-fact recall by **15.5 points**
  (95% CI 12.8 to 18.2).
- **A mixed comparison** that also changes history access reports a **68.7-point** advantage, of
  which **53.2 points** come from access, not selection.
- **Under bounded retention,** query-aware, dense and oracle selection all reach the retention ceiling.
  All 319 failures in the bounded recency condition are caused by eviction, not ranking errors.
- **On SQuAD** the retention ceiling still holds, while dense retrieval can beat lexical retrieval on
  natural text.
- **On LongMemEval,** a query-aware retriever reading the full history beats a recency baseline with a
  50-turn store by **+33.2 points** of evidence recall. With both reading that store, its gain is
  **+4.0 points** (95% CI 2.3 to 6.0).
- **On LoCoMo,** a rule that knows the future questions retains evidence for **53.4 points** more
  questions than the best query-blind rule. The headroom lies in retention, not retrieval.
- **Retrieval on dialogue is not saturated:** a pre-specified cross-encoder reranker gains +12.9 points
  on LoCoMo with every turn kept, but does not close the gap.

These numbers measure whether the evidence is available to the model, not answer accuracy.

**Takeaway:** bounded-memory evaluations should hold access fixed and report retention and selection
separately.

## Limitations

- **Evidence availability, not answers:** the main metric is whether the needed evidence reaches the
  model. An LLM reader at the end of the pipeline is a secondary check.
- **Not in the repo:** the datasets and API keys. The `related-work-2026` README explains how to get
  them; one study uses the Gemini API and one needs a local Ollama model.

## Original prototype on this branch

This repository began in December 2025 as a learned memory-policy agent. Auditing it showed that its
evaluation measured access rather than memory:

- the strongest methods re-ranked the full history, while the weakest saw only a buffer;
- a template bug blanked the queried attribute;
- distractors carried a detectable prefix;
- episodes were not seeded.

The paper was built to fix those problems. The prototype's numbers, such as its 82.5% embedding-baseline
accuracy, are confounded and should not be cited. On the paper branch the prototype is kept under
`legacy/` for history only.

## Citation

```bibtex
@misc{huang2026retention,
  title  = {What Should an Agent Remember? Disentangling Retention from Retrieval in Bounded-Memory Evaluation},
  author = {Huang, Juli},
  year   = {2026},
  eprint = {2610.00366},
  archivePrefix = {arXiv}
}
```
