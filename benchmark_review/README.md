# Offline Memory checks

Read LICENSE_AUDIT.md first. Run from the repository root with Python 3.11+, NumPy, sentence-transformers and CPU PyTorch. Cache sentence-transformers/all-mpnet-base-v2 at e8c3b32edf5434bc2275fc9bab85f82640a19130. Obtain ConvoMem in a fresh working directory via extensions_dec20/fetch.py (revision e3e9b39115b02346824c70d349350de738f8be41). Obtain the [bAbI archive](https://s3.amazonaws.com/text-datasets/babi_tasks_1-20_v1-2.tar.gz) separately. The reconstruction checks sorted input hashes and the bAbI digest. Run without Python optimization.

    python benchmark_review/synthetic.py > /tmp/fictional.jsonl
    python benchmark_review/rebuild.py /path/to/inputs /path/to/tasks.tar.gz
    python benchmark_review/analyze.py
    python -m unittest discover -s benchmark_review

Optional --cache DIR uses local vectors.npy, external.npy and syn.npy in dataset order, question followed by messages. Without it the program recomputes embeddings. This verifies retrieval and cluster assignment. The reader analysis uses saved binary outcomes. Regenerating stochastic answers would require fresh calls with checks_dec21/README.md settings. No live calls occur here.

For each method, counts are [hit, exact, UNKNOWN] for suffix and full history. exact_delta is the full-minus-bounded percentage-point difference averaging component means, followed by pointwise 95% percentile limits and the min and max after deleting one component. Resample intact groups with replacement 10,000 times using seed 20261221. The estimand weights each family or connected component equally, regardless of size. Grouping is heuristic. No claim of independent human histories or simultaneous coverage.

## External dialogue check

Download the two [MultiWOZ 2.2 test files](https://github.com/budzianowski/multiwoz/tree/fe0c8e65cfcd8462bd33c86e35f21addc84ca82b/data/MultiWOZ_2.2/test) to a local directory. Run python benchmark_review/natural.py DIRECTORY and compare with natural_counts.json. The script checks both source hashes before encoding. No external reader is invoked. Use at least six user turns, a single final value in the selected field (area, day or bookday), and a literal match on a user turn where the field has that same value. Keep one eligible field per dialogue by lowest SHA-256 of dialogue ID, separator and field name. The query includes the domain and field only. Compare the top two within all user turns and the most recent four. Recency takes the last two. Literal matches can be incidental and miss paraphrases. No speaker independence assumption.

The stale indicator in synthetic_scores.json is one when an updated example received a word-exact match to its superseded value. It is computed against the original assignment using the same normalization as the exact score.
