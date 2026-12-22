# Contribution audit

This is a targeted comparison, not a priority certification. Authorship of an implementation does not imply that its components are new.

* [Huang, September 2026](https://arxiv.org/abs/2610.00366) already reports the crossed retention and selection protocol, common seeded streams, retention ceiling, matched-access contrast and SQuAD transfer. Treat these as the foundation of this study, not new results relative to the preprint.
* [LongMemEval](https://arxiv.org/abs/2410.10813) examines indexing, retrieval, reading and knowledge updates. [WhenLoss](https://arxiv.org/abs/2605.24579) compares complete stored memory, retrieved memory and oracle evidence. Diagnosing stage-specific losses has precedent.
* [STALE](https://arxiv.org/abs/2605.06527) and [StaleBench](https://arxiv.org/abs/2611.19752) already address outdated facts. Report the exact superseded answers as a small controlled failure analysis. Three errors cannot support a general claim that larger stores cause stale answers.
* [MultiWOZ 2.2](https://aclanthology.org/2020.nlp4convai-1.13/) contributes the source dialogues and state annotations. The present analysis constructs a retrieval proxy. It does not evaluate a state tracker or verify user identity.

The strongest contribution to defend is a reproducible comparison that varies the store and the selection rule separately, traces evidence from storage to the answer, and tests whether the interpretation changes under chronology, overlap and shared availability controls. The KDD extension adds those robustness checks and transfer analyses. Do not claim invention of BM25, MPNet, rank fusion, Shapley attribution, clustering, bootstrap inference or the general memory update task.
