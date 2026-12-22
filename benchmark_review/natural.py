"""MultiWOZ 2.2 test only. Score text availability, never infer a reader answer."""

import argparse, hashlib, json, re
from collections import Counter
from pathlib import Path
import numpy as np
from synthetic import select, words

REV = "fe0c8e65cfcd8462bd33c86e35f21addc84ca82b"
DIGESTS = [
    "d6f43876cf130fdb2dfa8f96bc056b0995354137f02122e004925d01264ed386",
    "89af95d8f596a448e733d59b31be78f1dd1632eddd99d5cb298a3fcb1ac9d185",
]


def dialogs(folder):
    seen = set()
    for n, sha in enumerate(DIGESTS, 1):
        b = (folder / f"dialogues_{n:03}.json").read_bytes()
        if hashlib.sha256(b).hexdigest() != sha:
            raise ValueError("source changed")
        for r in json.loads(b):
            if r["dialogue_id"] in seen:
                raise ValueError("duplicate dialogue")
            seen.add(r["dialogue_id"])
            yield r


def sample(d):
    turns = [t for t in d["turns"] if t["speaker"] == "USER"]
    if len(turns) < 6:
        return None
    ms = [t["utterance"] for t in turns]
    states = [
        {
            k: v[0]
            for f in t["frames"]
            for k, v in f["state"]["slot_values"].items()
            if len(v) == 1
        }
        for t in turns
    ]
    valid = []
    for key, val in sorted(states[-1].items()):
        domain, slot = key.split("-", 1)
        if (
            slot not in ("area", "day", "bookday")
            or val
            not in "north south east west centre monday tuesday wednesday thursday friday saturday sunday".split()
        ):
            continue
        found = [
            i for i, m in enumerate(ms) if val in words(m) and states[i].get(key) == val
        ]
        if found:
            valid.append((key, val, found))
    if not valid:
        return None
    # Deterministic choice independent of location, method and hits.
    key, val, found = min(
        valid,
        key=lambda z: hashlib.sha256((d["dialogue_id"] + "|" + z[0]).encode()).digest(),
    )
    domain, slot = key.split("-", 1)
    query = f"What {'area' if slot == 'area' else 'day'} did the user request for the {domain}?"
    return query, ms, found


def evaluate(data, domains=None):
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(4)
    enc = SentenceTransformer(
        "sentence-transformers/all-mpnet-base-v2",
        revision="e8c3b32edf5434bc2275fc9bab85f82640a19130",
        device="cpu",
        local_files_only=True,
    )
    texts = sorted({s for q, ms, _ in data for s in [q] + ms})
    vec = dict(
        zip(
            texts,
            enc.encode(texts, normalize_embeddings=True, show_progress_bar=False),
            strict=True,
        )
    )
    totals = Counter()
    shared = Counter()
    for q, ms, hits in data:
        scores = np.array([vec[m].astype(float) @ vec[q].astype(float) for m in ms])
        pair = []
        for tag, k in [("full", len(ms)), ("last4", 4)]:
            shift = len(ms) - k
            totals[tag + "_available"] += int(max(hits) >= shift)
            for method, ix in select(q, ms[-k:], scores[-k:]).items():
                pick = ix[:2] if method != "recent" else ix[-2:]
                hit = int(any(j + shift in hits for j in pick))
                if method == "dense":
                    pair.append(hit)
                totals[tag + "_" + method] += hit
                if max(hits) >= len(ms) - 4:
                    shared[tag + "_" + method] += hit
        if domains is not None:
            domains.setdefault(q.split()[-1].rstrip("?"), []).append(
                (*pair, max(hits) >= len(ms) - 4)
            )
    return dict(n=len(data), counts=dict(totals), shared=dict(shared))


if __name__ == "__main__":
    import sys

    rows = list(dialogs(Path(sys.argv[1])))
    data = [x for r in rows if (x := sample(r))]
    if len({tuple(tuple(words(m)) for m in ms) for q, ms, h in data}) != len(data):
        raise ValueError("repeated history")
    print(json.dumps(dict(total=len(rows), **evaluate(data)), indent=2))
