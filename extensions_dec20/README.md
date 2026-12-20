# From retrieval hits to reader answers

This pilot constructs 86 histories from Salesforce/ConvoMem. It is separate from the official benchmark and LoCoMo. Run from this directory.

1. Run `python fetch.py` to download single-evidence user-fact files from revision e3e9b39115b02346824c70d349350de738f8be41. Keep inputs local. Set CONVO_INPUT to the inputs directory.
2. Cache sentence-transformers/all-mpnet-base-v2 (e8c3b32edf5434bc2275fc9bab85f82640a19130) and google/flan-t5-large (0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a). We used Python 3.9, torch 2.8.0, transformers 4.57.6, sentence-transformers 5.1.2 and NumPy 2.0.2.
3. Run `python transfer.py "$CONVO_INPUT"` on CPU. The original query hashes and retrieval hits in memory_checked.json guard against changing questions or dense rankings at 50 and 100 messages. Each row contains the query hash, zero-based evidence position, full hit, bounded hit and recency hit. transfer.json adds lexical retrieval and greedy reader outcomes. No message or answer text is stored.
4. Use Python 3.12, NumPy 2.5.5 and SciPy 1.18.1 for `python summarize.py` and `python -m unittest -v`. The paired bootstrap resamples persona IDs. Reused templates could induce dependence. The tests for constructing histories require CONVO_INPUT.

The ranking uses cosine similarity or word-set Jaccard. The same marked message must appear once per window. We shuffle records within each persona, take the first eligible question and shuffle the eligible sessions. The start is uniform over feasible starts that keep the target in view. This does not reconstruct real chronology. Exact match ignores case and punctuation but can reject paraphrases.
