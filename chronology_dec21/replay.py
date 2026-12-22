"""Rebuild strict LongMemEval rankings after timestamp truncation, without APIs."""
import hashlib
import json
from pathlib import Path
import re
import sys
from datetime import datetime
from collections import Counter
import numpy as np
from rank_bm25 import BM25Okapi
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"



def key(text):
    return hashlib.sha256(text.encode()).digest()


def when(s):
    return datetime.strptime(s, "%Y/%m/%d (%a) %H:%M")


def prepare(x):
    dates = x["haystack_dates"]
    if len(dates) != len(x["haystack_sessions"]):
        raise ValueError("missing session or timestamp")
    text, required, hashes = [], set(), set()
    t0 = when(x["question_date"])
    cutoff = 0
    for i in sorted(range(len(dates)), key=lambda i: when(dates[i])):
        session = x["haystack_sessions"][i]
        for t in session:
            if t.get("has_answer"):
                required.add(len(text))
            text.append(t["role"] + ": " + t["content"])
        if when(dates[i]) <= t0:
            cutoff = len(text)
            hashes.add(key(json.dumps([(t["role"], t["content"]) for t in session])))
    if not required:
        raise ValueError("no required labels")
    return text, required, cutoff, hashes


def rank(scores):
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite scores")
    # Higher scores first, newest candidate first on ties.
    order = np.argsort(scores, kind="stable")[::-1]
    positions = np.empty(len(scores), dtype=int)
    positions[order] = np.arange(1, len(scores) + 1)
    return positions


def fused(a, b):
    return rank(1 / (60 + a) + 1 / (60 + b))


def diverse(vectors, cap=50):
    """Keep the latest member of the closest pair. No query or labels."""
    keep = []
    sim = np.full((cap + 1, cap + 1), -np.inf)
    for i, vec in enumerate(vectors):
        n = len(keep)
        if n:
            sim[:n, n] = np.einsum("ij,j->i", vectors[keep], vec)
        keep.append(i)
        if n == cap:
            older = int(sim.argmax()) // (cap + 1)
            del keep[older]
            ix = [j for j in range(cap + 1) if j != older]
            sim[:cap, :cap] = sim[np.ix_(ix, ix)]
    return keep


def evaluate(text, required, vec, query, qvec):
    hits = {}
    token = lambda s: re.findall("[a-z0-9]+", s.lower())
    # Independent dense similarities, each item scored only against the question.
    scores = np.einsum("ij,j->i", vec, qvec, dtype=np.float64)
    tokens = [token(t) for t in text]
    for name, ids in [("full", list(range(len(text)))),
                      ("fifo", list(range(max(0, len(text)-50), len(text)))),
                      ("diverse", diverse(vec))]:
        dense = rank(scores[ids])
        sparse = rank(BM25Okapi([tokens[i] for i in ids], k1=1.5, b=0.75, epsilon=0.25)
                      .get_scores(token(query))) if ids else np.array([], dtype=int)
        hits[name+"_retained"] = int(required.issubset(ids))
        hits[name+"_recent"] = int(required.issubset(ids[-5:]))
        for method, ranks in [("dense", dense), ("bm25", sparse), ("rrf", fused(dense, sparse))]:
            top = {ids[j] for j in np.flatnonzero(ranks <= 5)}
            hits[name+"_"+method] = int(required <= top)
    return hits


def choose(rows, salt):
    seen = set()
    output = []
    for r in sorted(rows, key=lambda r: key(salt + r[0])):
        if seen.isdisjoint(r[1]):
            output.append(r)
            seen.update(r[1])
    return output


def summarize(rows):
    counts = Counter()
    for r in rows:
        counts.update(r[2])
    n = len(rows)
    return dict(n=n, hits=dict(counts), **{
        name+"_pp": round(100*(counts[name]-counts["fifo_recent"])/n, 4)
        for name in ("full_dense", "fifo_dense", "fifo_bm25", "fifo_rrf") if name in counts})


def span(rows):
    samples = [summarize(choose(rows, str(i)+"/")) for i in range(100)]
    return {k: [min(s[k] for s in samples), max(s[k] for s in samples)]
            for k in samples[0] if k != "hits"}


def power(n, gap=.04, discord=.10, alpha=.05/3):
    """Exact paired test power averaged over binomial discordance counts."""
    if not 0 < discord <= 1 or abs(gap) > discord:
        raise ValueError("infeasible probabilities")
    m = np.arange(n+1)
    critical = binom.ppf(alpha/2, m, .5).astype(int)
    critical -= binom.cdf(critical, m, .5) > alpha/2
    p = (1 + gap/discord)/2
    reject = binom.cdf(critical, m, p) + binom.sf(m-critical-1, m, p)
    return float(np.sum(binom.pmf(m, n, discord) * reject))


def run(folder):
    raw = (folder/"longmemeval_s_cleaned.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE:
        raise ValueError("wrong benchmark")
    cache = folder/"mpnet_embeddings.npz"
    # Reconstruct the exact sorted text order of longmemeval_stream_study.all_texts.
    # Read only numeric arrays. Never deserialize the pickled text cache.
    source = json.loads(raw)
    texts = set()
    for x in source:
        if not x["question_id"].endswith("_abs"):
            texts.add(x["question"])
            texts.update(t["role"]+": "+t["content"] for s in x["haystack_sessions"] for t in s)
    lookup = {s: i for i, s in enumerate(sorted(texts))}
    with np.load(cache, allow_pickle=False) as z:
        v = z["vectors"]
    if len(lookup) != len(v) or not np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-5):
        raise ValueError("bad embedding data")
    original = {}
    with (ROOT/"results/extensions/longmemeval_stream_records.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            if r["K"] == 50 and r["retention_rule"] in ("keep_all", "recency") and r["selection"] in ("dense","recency"):
                tag = ("full" if r["retention_rule"] == "keep_all" else "fifo") + ("_dense" if r["selection"] == "dense" else "_recent")
                row = original.setdefault(r["qid"], {})
                if tag in row:
                    raise ValueError("duplicate record")
                row[tag] = r["rec_all"]
    rows, lost = [], Counter()
    for x in source:
        q = x["question_id"]
        if q.endswith("_abs"):
            continue
        text, targets, end, hashes = prepare(x)
        vec = v[[lookup[t] for t in text]]
        query = x["question"]
        qvec = v[lookup[query]]
        check = evaluate(text, targets, vec, query, qvec)
        if len(original[q]) != 4 or any(check[k] != value for k,value in original[q].items()):
            raise ValueError("disagreement with original records")
        later = end < len(text)
        removed = sum(i >= end for i in targets)
        lost["later_history"] += later
        lost["removed_labels"] += removed
        lost["partial_loss"] += 0 < removed < len(targets)
        lost["total_loss"] += removed == len(targets)
        lost["tied_sessions"] += x["haystack_dates"].count(x["question_date"])
        hits = evaluate(text[:end], targets, vec[:end], query, qvec) if later else check
        rows.append((q, hashes, hits, removed, later))
    if len(original) != 470 or len(rows) != 470 or {r[0] for r in rows} != set(original):
        raise ValueError("cohort mismatch")
    available = [r for r in rows if not r[3]]
    clean = [r for r in rows if not r[4]]
    return dict(losses=dict(lost), original=summarize([(q,None,x) for q,x in original.items()]),
                truncated=summarize(rows), available=summarize(available), clean=summarize(clean),
                disjoint_available=summarize(choose(available,"")), ranges_available=span(available),
                disjoint_clean=summarize(choose(clean,"")), ranges_clean=span(clean),
                design_power={n:round(power(n),6) for n in (100,470,700,800,1000)})


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), indent=2))
