"""Ordered multi-session retrieval with a session-overlap diagnostic."""

import json, hashlib, sys
from pathlib import Path
from collections import Counter
import numpy as np


def counts(scores, targets, k):
    start = max(0, len(scores) - k)
    top = set(start + np.argsort(-scores[start:], kind="stable")[:5])
    return dict(
        any=int(bool(top & targets)),
        all=int(targets <= top),
        retained=int(min(targets) >= start),
    )


def audit(folder):
    raw = (folder / "longmemeval_s_cleaned.json").read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest()
        == "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"
    )
    ref = {}
    with open("../results/extensions/longmemeval_stream_records.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if (
                r["K"] == 50
                and r["selection"] == "dense"
                and r["retention_rule"] in ("keep_all", "recency")
            ):
                ref[r["qid"], r["retention_rule"]] = (r["rec_all"], r["rec_any"])
    z = np.load(folder / "mpnet_embeddings.npz", allow_pickle=True)
    idx = {t: i for i, t in enumerate(z["texts"])}
    emb = z["vectors"]
    cases = []
    for x in json.loads(raw):
        if x["question_id"].endswith("_abs"):
            continue
        dated = sorted(
            zip(x["haystack_dates"], x["haystack_sessions"], strict=True),
            key=lambda a: a[0],
        )
        ev = set()
        text = []
        support = set()
        sessions = set()
        for date, s in dated:
            key = hashlib.sha256(
                json.dumps([(t["role"], t["content"]) for t in s]).encode()
            ).digest()
            sessions.add(key)
            for t in s:
                if t.get("has_answer"):
                    ev.add(len(text))
                    support.add(key)
                text.append(idx[t["role"] + ": " + t["content"]])
        if len(support) < 2:
            continue
        scores = np.einsum(
            "ij,j->i", emb[text], emb[idx[x["question"]]], dtype=np.float64
        )
        assert np.isfinite(scores).all()
        metrics = {}
        for tag, k in [("keep_all", len(text)), ("recency", 50)]:
            c = counts(scores, ev, k)
            assert (c["all"], c["any"]) == ref[x["question_id"], tag]
            metrics[tag] = c
        cases.append(
            (
                x["question_id"],
                sessions,
                support,
                len(ev),
                metrics,
                dated[-1][0] <= x["question_date"],
            )
        )

    def report(rows):
        return dict(
            n=len(rows),
            more_than_five=sum(x[3] > 5 for x in rows),
            **{
                tag: {
                    k: sum(x[4][tag][k] for x in rows)
                    for k in ["any", "all", "retained"]
                }
                for tag in ["keep_all", "recency"]
            },
        )

    def choose(salt):
        selected = []
        seen = set()
        for x in sorted(
            cases, key=lambda x: hashlib.sha256((salt + x[0]).encode()).digest()
        ):
            if x[1] & seen or not x[5]:
                continue
            selected.append(x)
            seen.update(x[1])
        assert sum(len(x[1]) for x in selected) == len(seen)
        return report(selected)

    reps = [choose(str(i) + "/") for i in range(100)]

    def span(v):
        return [min(v), max(v)]

    sensitivity = dict(
        n=span([r["n"] for r in reps]),
        **{
            tag: span([r[tag]["all"] / r["n"] for r in reps])
            for tag in ["keep_all", "recency"]
        },
    )
    return dict(
        order_sensitivity=sensitivity,
        all=report(cases),
        session_disjoint=choose(""),
        date_exclusions=sum(not x[5] for x in cases),
        shared_sessions=sum(
            n > 1 for n in Counter(k for x in cases for k in x[1]).values()
        ),
        shared_support=sum(
            n > 1 for n in Counter(k for x in cases for k in x[2]).values()
        ),
    )


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
