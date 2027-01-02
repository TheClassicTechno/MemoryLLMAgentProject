# Citation map for the revised manuscript

The line numbers point into the shared TeX. The last column locates supporting passages in the versions checked, counting the first PDF page as 1. Citation checks cover the specific uses below. They do not establish the validity of the cited experiments. Preprint pagination may differ from the proceedings. For Bélády we used indexed excerpts and a later paper, since retrieval of the full 1966 scan failed.

| Source | TeX lines | Scope | Evidence |
|---|---|---|---|
| [gururangan-etal-2018-annotation](https://aclanthology.org/N18-2017/) | main 82 | Hypothesis-only annotation cues in NLI. | [p. 1](https://aclanthology.org/N18-2017.pdf#page=1) |
| [mccoy-etal-2019-right](https://aclanthology.org/P19-1334/) | main 82 | Lexical overlap as a syntactic shortcut. | [p. 1](https://aclanthology.org/P19-1334.pdf#page=1) |
| [rajpurkar-etal-2016-squad](https://aclanthology.org/D16-1264/) | main 263 | Source of questions and spans. The ten-sentence stream is ours. | [p. 2](https://aclanthology.org/D16-1264.pdf#page=2) |
| [reimers-gurevych-2019-sentence](https://aclanthology.org/D19-1410/) | main 159 | Sentence embedding method. The exact checkpoint comes from the experiment configuration. | [p. 1](https://aclanthology.org/D19-1410.pdf#page=1) |
| [maharana-etal-2024-evaluating](https://aclanthology.org/2024.acl-long.747/) | main 78, main 274 | LoCoMo tasks and dataset. The filtering and sample sizes are ours. | [p. 1](https://aclanthology.org/2024.acl-long.747.pdf#page=1) |
| [belady1966study](https://doi.org/10.1147/sj.52.0078) | main 70 | Offline replacement with foresight. Our question oracle has a different objective. | MIN discussion (excerpts), corroborated by [H₂O, discussion of offline caching](https://arxiv.org/pdf/2306.14048). Full primary text unverified. |
| [oneil1993lruk](https://doi.org/10.1145/170035.170081) | main 70 | LRU-K uses past references. No implementation comparison. | [p. 1](https://www.cs.cmu.edu/~christos/courses/721-resources/p297-o_neil.pdf#page=1) |
| [park2023generative](https://doi.org/10.1145/3586183.3606763) | main 45, main 72 | Recency, relevance and importance in agent retrieval. | [p. 2](https://arxiv.org/pdf/2304.03442#page=2) |
| [zhong2024memorybank](https://ojs.aaai.org/index.php/AAAI/article/view/29946) | main 45, main 72 | Forgetting schedule in MemoryBank. Checked the AAAI PDF after a metadata lookup returned no title. | [p. 1](https://arxiv.org/pdf/2305.10250#page=1) |
| [liu2024lost](https://doi.org/10.1162/tacl_a_00638) | main 82 | Sensitivity to evidence position. Does not establish an update effect. | [p. 1](https://arxiv.org/pdf/2307.03172#page=1) |
| [robertson2009probabilistic](https://doi.org/10.1561/1500000019) | chronology 30, main 713 | Probabilistic retrieval and BM25. Parameters come from our code. | [p. 1](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf#page=1) |
| [chung2024scaling](https://jmlr.org/papers/v25/23-0870.html) | convomem 12, main 229 | Instruction tuning behind FLAN. Reader sizes and decoding are local choices. | [p. 1](https://arxiv.org/pdf/2210.11416#page=1) |
| [xiao2024efficient](https://arxiv.org/abs/2309.17453) | main 70 | Initial tokens plus a recent window. | [p. 1](https://arxiv.org/pdf/2309.17453#page=1) |
| [zhang2023h2o](https://arxiv.org/abs/2306.14048) | main 70 | Attention-based token retention. | [p. 2](https://arxiv.org/pdf/2306.14048#page=2) |
| [packer2023memgpt](https://arxiv.org/abs/2310.08560) | main 45, main 72 | Memory paging between context and storage. | [p. 1](https://arxiv.org/pdf/2310.08560#page=1) |
| [chhikara2025mem0](https://arxiv.org/abs/2504.19413) | main 45, main 72 | Extracted memories. Removed the version-dependent numerical range. | [p. 3](https://arxiv.org/pdf/2504.19413#page=3) |
| [xu2025amem](https://doi.org/10.52202/085713-0593) | main 45, main 72 | Linked notes. Checked 432 and 16,977 against the NeurIPS GPT-4o-mini rows, not our memory budgets. | NeurIPS PDF p. 6, GPT-4o-mini rows |
| [wang2023recursively](https://doi.org/10.1016/j.neucom.2025.130193) | main 72 | Recursive summaries. | [p. 1](https://arxiv.org/pdf/2308.15022#page=1) |
| [wu2025longmemeval](https://arxiv.org/abs/2410.10813) | chronology 5, main 74, main 316, roundtwo 3 | Dataset and indexing, retrieval and reading stages. Postdating and overlap are our analysis. | [p. 1](https://arxiv.org/pdf/2410.10813#page=1) |
| [hu2025memoryagentbench](https://proceedings.iclr.cc/paper_files/paper/2026/file/fd1eff9dd295df50a41f2521942fa31d-Paper-Conference.pdf) | main 78, roundtwo 3 | ICLR paper confirms learning and selective forgetting. No matched-compute assertion. | [p. 1](https://proceedings.iclr.cc/paper_files/paper/2026/file/fd1eff9dd295df50a41f2521942fa31d-Paper-Conference.pdf#page=1) |
| [weston2016babi](https://arxiv.org/abs/1502.05698) | convomem 70, main 82 | Controlled tasks and bAbI. The subset and scores come from local checks. | [p. 1](https://arxiv.org/pdf/1502.05698#page=1) |
| [hsieh2024ruler](https://arxiv.org/abs/2404.06654) | main 82 | Example of a controlled long-context generator. | [p. 1](https://arxiv.org/pdf/2404.06654#page=1) |
| [song2020mpnet](https://arxiv.org/abs/2004.09297) | main 159 | Encoder architecture only. See model card for actual token limit. | [p. 1](https://arxiv.org/pdf/2004.09297#page=1) |
| [qwen2026qwen35](https://qwen.ai/blog?id=qwen3.5) | main 229 | Official model family page. The linked model card identifies the reader, not a validation of local outputs. | [9B model card](https://huggingface.co/Qwen/Qwen3.5-9B) |
| [rasmussen2025zep](https://arxiv.org/abs/2501.13956) | main 78 | Temporal graph comparison with full context. | [p. 7](https://arxiv.org/pdf/2501.13956#page=7) |
| [yu2026whenloss](https://arxiv.org/abs/2605.24579) | main 49, main 74 | Fixed-reader comparison across memory stages. | [p. 1](https://arxiv.org/pdf/2605.24579#page=1) |
| [kang2026retain](https://arxiv.org/abs/2607.17545) | main 78, main 304 | Budget-dependent choice between consolidation and raw records. | [p. 1](https://arxiv.org/pdf/2607.17545#page=1) |
| [huang2026contextfact](https://arxiv.org/abs/2611.29155) | main 49, main 74 | Diagnostic use of complete memory banks. | [p. 1](https://arxiv.org/pdf/2611.29155#page=1) |
| [nogueira2019passage](https://arxiv.org/abs/1901.04085) | main 716 | Methodological precedent for reranking. Not the specific checkpoint. | [p. 1](https://arxiv.org/pdf/1901.04085#page=1) |
| [liu-etal-2026-evalmem](https://aclanthology.org/2026.findings-emnlp.1134/) | main 74, main 237 | Operation-level diagnoses, distinct from a count of surviving items. | [p. 1](https://aclanthology.org/2026.findings-emnlp.1134.pdf#page=1) |
| [uddin-etal-2026-recall](https://aclanthology.org/2026.findings-acl.1337/) | main 78 | Forgetting as an evaluation objective. | [p. 1](https://aclanthology.org/2026.findings-acl.1337.pdf#page=1) |
| [chao2026stale](https://arxiv.org/abs/2605.06527) | main 78 | Validity over time. | [p. 1](https://arxiv.org/pdf/2605.06527#page=1) |
| [patel2026supersede](https://arxiv.org/abs/2606.27472) | main 78 | Updating superseded facts. | [p. 1](https://arxiv.org/pdf/2606.27472#page=1) |
| [chen2026learning](https://arxiv.org/abs/2606.12945) | main 80 | Learning a value function before the query. The classifier here is a separate implementation. | [p. 1](https://arxiv.org/pdf/2606.12945#page=1) |
| [song2026retrieval](https://arxiv.org/abs/2608.20400) | main 74 | Indirect prerequisites can disappear during retention. | [p. 1](https://arxiv.org/pdf/2608.20400#page=1) |
| [xu2026delivered](https://arxiv.org/abs/2611.01718) | main 74, main 237 | Evidence reaching the reader versus being used. | [p. 1](https://arxiv.org/pdf/2611.01718#page=1) |
| [pakhomov2025convomem](https://arxiv.org/abs/2511.10523) | convomem 4 | ConvoMem source. Our constructed windows change session order. | [p. 1](https://arxiv.org/pdf/2511.10523#page=1) |
| [cormack2009rrf](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf) | chronology 30 | Reciprocal rank fusion. The local code determines ranking ties. | [p. 1](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf#page=1) |
| [card2020power](https://aclanthology.org/2020.emnlp-main.745/) | chronology 38 | Motivation for prospective power, not a source for our computed power values. | [p. 1](https://aclanthology.org/2020.emnlp-main.745.pdf#page=1) |
| [zang-etal-2020-multiwoz](https://aclanthology.org/2020.nlp4convai-1.13/) | convomem 85 | MultiWOZ 2.2 source. Our field and history restrictions are additional. | [p. 1](https://aclanthology.org/2020.nlp4convai-1.13.pdf#page=1) |
| [huang2026bounded](https://arxiv.org/abs/2610.00366) | main 80 | Earlier public version of this study. Extend the comparison without implying a separate replication. | [p. 1](https://arxiv.org/pdf/2610.00366#page=1) |
| [murshed2026stalebench](https://arxiv.org/abs/2611.19752) | main 78 | Stale retrieval under underspecified queries. | [p. 1](https://arxiv.org/pdf/2611.19752#page=1) |
| [pardawala2026cora](https://arxiv.org/abs/2611.10238) | main 76 | Shared output-token budgets in context selection. Our main comparison holds turn identities fixed. | [p. 1](https://arxiv.org/pdf/2611.10238#page=1) |
| [roshchupkin2026evicover](https://arxiv.org/abs/2611.10170) | main 76 | Tracks multi-turn support through retrieval and context preparation. | [p. 1](https://arxiv.org/pdf/2611.10170#page=1) |
| [lia2026lre](https://arxiv.org/abs/2606.20954) | chronology 110, main 80 | Learned verbatim eviction. We did not reproduce LRE or compare its published scores directly. | [p. 1](https://arxiv.org/pdf/2606.20954#page=1) |
| [li2026ember](https://arxiv.org/abs/2606.05894) | main 76 | Evidence capsules, retained source tokens and separate retention and read metrics. | [Abstract, v2](https://arxiv.org/abs/2606.05894v2) |

The [MPNet model card](https://huggingface.co/sentence-transformers/all-mpnet-base-v2) and cached sentence encoder configuration identify the 768 dimensions and 384-token limit. The [reranker snapshot](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a) is pinned in the score metadata. The [Qwen model card](https://huggingface.co/Qwen/Qwen3.5-9B) identifies the base model. The local quantization and options are separate.
