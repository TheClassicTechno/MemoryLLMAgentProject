"""The same bounded-memory study, run on real SQuAD text instead of the generator.

Nothing about the method changes. The retention rules, the selection rules, the
recall metric and the bootstrap are imported from `study.py` and called
unmodified; only the source of the episodes differs. That is the point: if the
retention ceiling is a property of bounded memory rather than of our synthetic
generator, it should survive the swap to natural text with real questions.

Episode construction, per SQuAD question:
  - the target paragraph is split into sentences; the sentence containing the
    answer span is the required fact,
  - sentences from other, randomly chosen paragraphs are added as distractors
    until the stream reaches `NUM_FACTS`,
  - the stream is shuffled and timestamped, and the SQuAD question is the query.

Distractors here are real English sentences on unrelated topics, so unlike the
synthetic benchmark nothing lexically marks them. Requires sentence-transformers:

    /Users/julih/Documents/evaluateLDR/.venv/bin/python3 neurips_experiments/squad_stream_study.py
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import study  # noqa: E402
from study import (  # noqa: E402
    RESULTS_DIR,
    RETENTION_RULES,
    Record,
    bootstrap_ci,
    mean_rate,
    paired_bootstrap_diff,
    retain,
    select,
)

SQUAD = Path(__file__).resolve().parent.parent / "data" / "squad_dev-v1.1.json"
MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
SEED = 20260829
N_QUESTIONS = 300
NUM_FACTS = 10
K_MEMORY = 5
K_RETRIEVAL = 3
SELECTIONS = ["random", "recency", "jaccard", "dense", "oracle"] + study.TASK3_SELECTION_RULES
# Task 3 rerun output. The committed squad_stream_results.json (5 selection rules) is
# never overwritten: this file is opened with mode "x".
OUT = RESULTS_DIR / "squad_stream_results_task3.json"

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


class SFact:
    """Duck-types `study.Fact`: the rules only touch these four attributes."""

    __slots__ = ("fact_id", "content", "timestamp", "fact_type")

    def __init__(self, fact_id, content, timestamp, fact_type):
        self.fact_id = fact_id
        self.content = content
        self.timestamp = timestamp
        self.fact_type = fact_type


def sentences(text: str) -> list[str]:
    return [s.strip() for s in SENT_SPLIT.split(text.strip()) if len(s.strip()) > 15]


def build_episodes(rng: random.Random):
    raw = json.loads(SQUAD.read_text())
    paras = [p for a in raw["data"] for p in a["paragraphs"]]

    # Pre-split every paragraph once; keep only those we can actually use.
    pool = []
    for p in paras:
        sents = sentences(p["context"])
        if len(sents) >= 2:
            pool.append((p, sents))

    candidates = []
    for p, sents in pool:
        for qa in p["qas"]:
            if not qa["answers"]:
                continue
            ans = qa["answers"][0]
            start = ans["answer_start"]
            # Locate the sentence containing the answer span by character offset.
            off, req = 0, None
            for s in sents:
                idx = p["context"].find(s, off)
                if idx == -1:
                    continue
                if idx <= start < idx + len(s):
                    req = s
                    break
                off = idx + len(s)
            if req is not None and ans["text"].lower() in req.lower():
                candidates.append((qa["question"], req, sents, ans["text"]))

    rng.shuffle(candidates)
    chosen = candidates[:N_QUESTIONS]

    episodes = []
    for eid, (question, req, sents, answer) in enumerate(chosen):
        relevant = list(dict.fromkeys(sents))
        if len(relevant) > NUM_FACTS - 2:
            # Keep the required sentence plus a random subset of its paragraph.
            others = [s for s in relevant if s != req]
            rng.shuffle(others)
            relevant = [req] + others[: NUM_FACTS - 3]
        n_dist = NUM_FACTS - len(relevant)
        distractors = []
        while len(distractors) < n_dist:
            _, ds = pool[rng.randrange(len(pool))]
            cand = ds[rng.randrange(len(ds))]
            if cand not in relevant and cand not in distractors:
                distractors.append(cand)

        items = [(s, "relevant") for s in relevant] + [(s, "distractor") for s in distractors]
        rng.shuffle(items)
        facts = [SFact(i, c, i, t) for i, (c, t) in enumerate(items)]
        required_id = next(f.fact_id for f in facts if f.content == req)
        episodes.append({
            "episode_id": eid, "facts": facts, "question": question,
            "required_fact_id": required_id, "answer": answer,
        })
    return episodes


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    rng = random.Random(SEED)
    episodes = build_episodes(rng)
    print(f"built {len(episodes)} SQuAD episodes ({NUM_FACTS} sentences each)")

    # Embed every string this run will ever score, then reuse study.select verbatim.
    from sentence_transformers import SentenceTransformer
    import numpy as np

    texts = sorted({f.content for e in episodes for f in e["facts"]}
                   | {e["question"] for e in episodes})
    print(f"encoding {len(texts)} sentences/questions with {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)
    vecs = model.encode(texts, normalize_embeddings=True, batch_size=64, show_progress_bar=False)
    study._EMB = {t: np.asarray(v, dtype=np.float32) for t, v in zip(texts, vecs)}

    # dense_rerank: no SQuAD buffer holds more than RERANK_CANDIDATES items, so the pool is
    # the whole buffer, a subset of the episode's sentences. Score every (question,
    # sentence) pair of each episode once, with the same model and settings as the
    # synthetic cache, and hand the scores to study.select through study._RERANK.
    import rerank_cache

    assert NUM_FACTS <= study.RERANK_CANDIDATES
    pairs = sorted({(e["question"], f.content) for e in episodes for f in e["facts"]})
    print(f"scoring {len(pairs)} (question, sentence) pairs with {study.RERANK_MODEL}")
    scores = rerank_cache.score_pairs(pairs)
    study._RERANK = {p: float(x) for p, x in zip(pairs, scores)}

    out = {
        "config": {
            "environment": "SQuAD v1.1 dev, streaming bounded-memory recall",
            "source": "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json",
            "seed": SEED, "n_questions": len(episodes), "num_facts": NUM_FACTS,
            "k_memory": K_MEMORY, "k_retrieval": K_RETRIEVAL,
            "dense_model": MODEL_NAME,
            "metric": "recall of the answer-bearing sentence within the selected top-k",
            "independent_unit": "question",
            "note": "distractors are real sentences from unrelated paragraphs; nothing marks them",
            "selections": SELECTIONS,
            "dense_model_revision_loaded": rerank_cache.hub_revision(MODEL_NAME),
            "task3": dict(study.task3_settings(), cross_encoder_settings=rerank_cache.settings(),
                          n_rerank_pairs_scored=len(pairs)),
        },
        "matrix": {},
    }

    cells: dict[tuple[str, str], list[Record]] = {}
    for ret in RETENTION_RULES:
        out["matrix"][ret] = {}
        for sel in SELECTIONS:
            r = random.Random(SEED)
            recs = []
            for e in episodes:
                buf = retain(ret, e["facts"], K_MEMORY, r)
                buf_ids = [f.fact_id for f in buf]
                chosen = select(sel, buf, e["question"], K_RETRIEVAL, e["required_fact_id"], r)
                sel_ids = [f.fact_id for f in chosen]
                assert len(sel_ids) <= K_RETRIEVAL
                recs.append(Record(
                    episode_id=e["episode_id"], question_id=0, retention=ret, selection=sel,
                    informative=True, k_memory=K_MEMORY, k_retrieval=K_RETRIEVAL,
                    distractor_density=0.0, required_fact_id=e["required_fact_id"],
                    retained_ids=buf_ids, selected_ids=sel_ids,
                    retained=int(e["required_fact_id"] in buf_ids),
                    recalled=int(e["required_fact_id"] in sel_ids),
                    delay=len(e["facts"]) - 1 - e["required_fact_id"],
                ))
            cells[(ret, sel)] = recs
            lo, hi = bootstrap_ci(recs)
            out["matrix"][ret][sel] = {
                "recall": mean_rate(recs), "ci95": [lo, hi],
                "retention_rate": mean_rate(recs, "retained"), "n": len(recs),
            }

    # Ceiling check: recall must never exceed the retention rate.
    violations = []
    for ret in RETENTION_RULES:
        ceil = out["matrix"][ret]["oracle"]["retention_rate"]
        for sel in SELECTIONS:
            if out["matrix"][ret][sel]["recall"] > ceil + 1e-12:
                violations.append([ret, sel])
    out["ceiling_check"] = {"n_cells": len(RETENTION_RULES) * len(SELECTIONS),
                            "violations": violations}
    assert not violations, violations

    out["contrasts"] = {}
    for name, a, b in [
        ("dense_vs_jaccard_given_keep_all", ("keep_all", "dense"), ("keep_all", "jaccard")),
        ("dense_vs_jaccard_given_recency_buffer", ("recency", "dense"), ("recency", "jaccard")),
        ("dense_vs_oracle_given_recency_buffer", ("recency", "dense"), ("recency", "oracle")),
        ("jaccard_vs_recency_given_recency_buffer", ("recency", "jaccard"), ("recency", "recency")),
        ("access_effect_on_dense", ("keep_all", "dense"), ("recency", "dense")),
    ]:
        d, lo, hi = paired_bootstrap_diff(cells[a], cells[b])
        out["contrasts"][name] = {"diff": d, "ci95": [lo, hi]}
    for name, a, b in study.TASK3_CONTRASTS:
        d, lo, hi = paired_bootstrap_diff(cells[a], cells[b])
        out["contrasts"][name] = {"diff": d, "ci95": [lo, hi]}

    # Task 3: gap to oracle (oracle minus each selector), every retention rule.
    out["gap_to_oracle"] = {}
    for ret in RETENTION_RULES:
        out["gap_to_oracle"][ret] = {}
        for sel in SELECTIONS:
            if sel != "oracle":
                d, lo, hi = paired_bootstrap_diff(cells[(ret, "oracle")], cells[(ret, sel)])
                out["gap_to_oracle"][ret][sel] = {"gap": d, "ci95": [lo, hi]}

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT, "x") as fh:
        fh.write(json.dumps(out, indent=2))

    print(f"\n{'retention':<12}" + "".join(f"{s:>10}" for s in SELECTIONS) + f"{'ceiling':>10}")
    for ret in RETENTION_RULES:
        row = f"{ret:<12}" + "".join(f"{out['matrix'][ret][s]['recall']*100:>10.1f}" for s in SELECTIONS)
        print(row + f"{out['matrix'][ret]['oracle']['retention_rate']*100:>10.1f}")
    print("\ncontrasts (pp):")
    for k, v in out["contrasts"].items():
        print(f"  {k:<44}{v['diff']*100:+7.1f}  [{v['ci95'][0]*100:+.1f}, {v['ci95'][1]*100:+.1f}]")
    print(f"\nceiling violations: {len(violations)}/{out['ceiling_check']['n_cells']} cells")


if __name__ == "__main__":
    main()
