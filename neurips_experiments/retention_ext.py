"""Extensions to the harness that leave study.py unmodified.

study.py is owned by another task this month (selector work), so new rules live here and
import study.py instead of editing it.

Contents
  frequency_fast(facts, k)
      Exact re-implementation of study.retain("frequency", ...) for long streams. The original
      re-tokenizes and re-sums every buffered item at every eviction, which is O(T*K*len) and too
      slow on 500-turn LongMemEval streams. This version keeps each buffered item's integer token
      count sum up to date incrementally. The score is still `int_sum / len(tokens)` with ties
      broken by the older timestamp, so floats and tie-breaks are identical to the original.
      tests/test_retention_ext.py checks equality on randomized streams.
  future_oracle(facts, k, needed)
      PRIVILEGED retention (like type_oracle): it sees the required item ids of every query that
      will be asked of the stream. When all queries come after the stream, Belady's optimal
      offline policy reduces to choosing the final K items, so the rule picks them by greedy
      maximum coverage of queries (a query counts only if ALL its required items are kept), ties
      broken toward more recent items, and fills any leftover capacity with the most recent items.
      It is an upper bound on what a query-blind rule could retain, not an implementable rule.
  oracle_select_multi(candidates, required_ids, k)
      Oracle selection for queries with several required items: retained required items first
      (newest first), then the newest other items.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import study  # noqa: E402


def frequency_fast(facts, k, tokens_of=None):
    """Identical output to study.retain("frequency", facts, k, rng) (rng is unused there)."""
    tok = tokens_of or (lambda f: study.tokenize(f.content))
    counts: dict[str, int] = {}
    buf = []            # facts, in admission order
    sums = {}           # id(fact) -> sum of counts over its tokens
    toks = {}           # id(fact) -> token set
    postings: dict[str, set[int]] = {}  # token -> ids of buffered facts containing it
    for fact in facts:
        t = tok(fact)
        for w in t:
            counts[w] = counts.get(w, 0) + 1
            for fid in postings.get(w, ()):
                sums[fid] += 1
        fid = id(fact)
        toks[fid] = t
        sums[fid] = sum(counts[w] for w in t)
        for w in t:
            postings.setdefault(w, set()).add(fid)
        buf.append(fact)
        if len(buf) > k:
            # Same key as study.retain: (sum/len, timestamp); min() keeps the first minimum,
            # and buf is in the same order as the original's list, so ties resolve identically.
            victim = min(buf, key=lambda f: (sums[id(f)] / len(toks[id(f)]), f.timestamp))
            buf.remove(victim)
            vid = id(victim)
            for w in toks[vid]:
                postings[w].discard(vid)
            del sums[vid], toks[vid]
        assert len(buf) <= k
    return buf


def future_oracle(facts, k, needed):
    """needed: list of sets of fact_ids, one per query asked after the stream."""
    by_id = {f.fact_id: f for f in facts}
    queries = [set(q) & set(by_id) for q in needed]
    queries = [q for q in queries if q]          # a query needing an absent item can't be helped
    kept: set[int] = set()
    open_q = list(range(len(queries)))
    while open_q:
        best, best_key = None, None
        for qi in open_q:
            new = queries[qi] - kept
            if len(kept) + len(new) > k:
                continue
            trial = kept | new
            gain = sum(1 for qj in open_q if queries[qj] <= trial)
            recency = max((by_id[i].timestamp for i in new), default=10 ** 12)
            key = (gain / max(len(new), 1), gain, recency)
            if best_key is None or key > best_key:
                best, best_key = qi, key
        if best is None:
            break
        kept |= queries[best]
        open_q = [qj for qj in open_q if not queries[qj] <= kept]
    for f in sorted(facts, key=lambda f: -f.timestamp):   # fill leftover capacity by recency
        if len(kept) >= k:
            break
        kept.add(f.fact_id)
    out = [f for f in facts if f.fact_id in kept]
    assert len(out) <= k
    return out


def oracle_select_multi(candidates, required_ids, k):
    req = set(required_ids)
    ranked = sorted(candidates, key=lambda f: (f.fact_id in req, f.timestamp), reverse=True)
    return ranked[:k]
