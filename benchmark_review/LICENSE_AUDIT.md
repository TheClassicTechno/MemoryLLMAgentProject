# Memory release review, 21 December 2026

**Hold public packaging.** The [KDD Datasets and Benchmarks call](https://kdd2027.kdd.org/datasets-and-benchmarks-track-call-for-papers/) asks for accessible data and open source tools at submission. No top-level project license was present at review. A public repository alone does not document permission. The inventory records upstream notices and conservative packaging decisions, without granting new rights.

| Input and upstream notice | Use and proposed handling |
| --- | --- |
| [LoCoMo](https://github.com/snap-research/locomo/blob/main/LICENSE.txt), CC BY-NC 4.0 | Use the ten-conversation source locally. For noncommercial reuse preserve attribution, source, license and change notices. Withhold excerpts, derived notes and audit text pending review. |
| [SQuAD v1.1](https://rajpurkar.github.io/SQuAD-explorer/), CC BY-SA 4.0 | Link to source for stream generation. Retain attribution and change notices and review ShareAlike requirements for adaptations separately from code. |
| [LongMemEval cleaned](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/blob/main/README.md), MIT per dataset card | Local chronological truncation. Retain copyright and permission notice with copies. Confirm scope for bundled source material. See chronology_dec21 for the earlier embedding dependency. |
| [ConvoMem](https://huggingface.co/datasets/Salesforce/ConvoMem), CC BY-NC 4.0 | Shuffled sessions and sampled windows. Use pinned download, retain attribution, license and changes. Keep raw and derived histories out of the candidate package. |
| [bAbI](https://huggingface.co/datasets/facebook/babi_qa), CC BY 3.0 per card | Weston et al., task 1, final questions only. Review original archive attribution before redistributing. Download locally. |
| [MPNet](https://huggingface.co/sentence-transformers/all-mpnet-base-v2), external encoder | Fetch weights separately. No models, embeddings, private caches, credentials or API transcripts in the candidate. |
| New synthetic fixtures, scripts and derived metrics | Confirm author and institutional rights, approve separate code and data licenses, then add notices. Synthetic identifiers are generated locally. Check API provider terms before publishing derived outputs. |
| Human review and historical model artifacts | Confirm consent scope separately for labels versus excerpts. Do not package annotations, reviewer identities, raw completions or model weights. |

Before release, obtain owner approval for each included artifact, audit the existing repository separately, reproduce on a clean machine, publish a versioned checksum manifest and verify the reviewer link without privileged access. No change here retroactively clears already tracked files. This inventory covers the study inputs and new scripts, not a full dependency or legal review.

## Additional dialogue source

[MultiWOZ 2.2](https://github.com/budzianowski/multiwoz/tree/fe0c8e65cfcd8462bd33c86e35f21addc84ca82b/data/MultiWOZ_2.2) is distributed in a repository with an [MIT notice](https://github.com/budzianowski/multiwoz/blob/fe0c8e65cfcd8462bd33c86e35f21addc84ca82b/LICENSE). Attribute Zang et al. (2020). Include only code, file digests and aggregate counts here. Confirm dataset-specific rights and preserve all applicable notices before any separate redistribution of dialogue text.

The lead author reports joint authorship of the original Memory code and methods. This provenance statement is separate from approval of a specific license. No project license or third-party redistribution grant is issued by this inventory.
