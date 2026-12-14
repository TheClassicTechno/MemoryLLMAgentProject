"""Retention vs. retrieval on LoCoMo: long, multi-session conversational memory.

QUESTION (NAACL revision, 2026-10-12; plan: idss-backend/NAACL/cross_paper_plan.md, E2/E3)
    Do the synthetic findings (retention ceiling; access dominates a mixed
    comparison) hold on genuinely multi-turn, temporally structured dialogue,
    and what happens with a compressed (extracted-observation) memory?

PREDICTIONS (written before running)
    P1  Recall <= retention in every cell (holds by construction for exact
        evidence retention; checked as a pipeline assertion, not a finding).
    P2  In the mixed contrast (unbounded + dense vs. recency_K + recency), the
        access term is larger than the matched-access query-awareness term at
        the pre-specified headline budget K=50.
    P3  Compressed memory (LoCoMo's per-session observations, which cite their
        source turns) has a lower evidence ceiling than raw turns, because
        extraction drops some evidence before any query is seen.
KILL / WEAKENING
    If at K=50 the access term is not larger than the query-awareness term,
    P2 fails and the synthetic "access dominates" finding does not transfer
    to LoCoMo; reported as such.

DESIGN
    - Data: LoCoMo (Maharana et al., 2024), locomo10.json, 10 conversations.
      Questions: categories 1-4 (category 5 is adversarial/unanswerable) with
      exactly one evidence turn that resolves to a real dialogue turn.
    - Stream: all dialogue turns of the conversation in order, rendered
      "Speaker: text". All questions are asked after the full stream, so a
      query-blind retention rule yields one buffer per conversation.
    - Retention rules (study.retain, unmodified): keep_all, recency, random,
      frequency. type_oracle is undefined here (no distractor labels).
    - Selection rules (study.select, unmodified): random, recency, jaccard,
      dense (all-mpnet-base-v2), oracle. Retrieval budget k=5.
    - Capacity sweep K in {25, 50, 100, 200} turns; headline K=50.
    - Compressed memory: LoCoMo observations (LLM-extracted facts released with
      the dataset, each citing source turn ids). An evidence turn counts as
      retained/recalled if a retained/selected observation cites it. Compared
      with raw turns at a matched whitespace-token budget: per conversation,
      the budget equals the token count of the raw recency buffer at K.
    - Independent unit: the conversation (questions within a conversation share
      one stream and one buffer). CIs: percentile bootstrap over the 10
      conversations (paired for contrasts), 2000 resamples, seed fixed.
OUTPUT
    results/naacl/locomo_stream_results.json (refuses to overwrite)

TASK 3 (2026-12-09, design/prespec_task3_selection.md)
    Adds the selection rules bm25 and dense_rerank as two more columns of the
    raw-turn grid, their paired contrasts, the gap to oracle for every selector,
    and the dense top-20 pool-recall diagnostic. Written to
    results/naacl/locomo_stream_results_task3.json (opened with mode "x"); the
    committed file above is not touched. The compressed-memory section is not
    extended and is recomputed unchanged.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import study  # noqa: E402
from study import retain, select  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "locomo" / "locomo10.json"
OUT = ROOT / "results" / "naacl" / "locomo_stream_results_task3.json"
MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
SEED = 20261012
K_GRID = [25, 50, 100, 200]
K_HEADLINE = 50
K_RETRIEVAL = 5
RETENTIONS = ["keep_all", "recency", "random", "frequency"]
SELECTIONS = ["random", "recency", "jaccard", "dense", "oracle"] + study.TASK3_SELECTION_RULES
RERANK_CHUNK = 2048  # pairs per cross-encoder call, only to print progress
N_BOOT = 2000


class SFact:
    __slots__ = ("fact_id", "content", "timestamp", "fact_type", "cites")

    def __init__(self, fact_id, content, timestamp, cites):
        self.fact_id = fact_id
        self.content = content
        self.timestamp = timestamp
        self.fact_type = "turn"
        self.cites = cites  # set of dia_ids this item is evidence for


def session_keys(conv):
    keys = [k for k in conv if k.startswith("session_") and not k.endswith("date_time")]
    return sorted(keys, key=lambda k: int(k.split("_")[1]))


def build(data):
    convs, dropped = [], 0
    for ci, x in enumerate(data):
        conv = x["conversation"]
        turns = []
        for sk in session_keys(conv):
            for t in conv[sk]:
                turns.append(SFact(len(turns), f"{t['speaker']}: {t['text']}", len(turns), {t["dia_id"]}))
        ids = {next(iter(t.cites)) for t in turns}
        obs = []
        for sk in sorted(x["observation"], key=lambda k: int(k.split("_")[1])):
            for speaker, items in x["observation"][sk].items():
                for text, did in items:
                    cites = set(did) if isinstance(did, list) else {did}
                    obs.append((text, cites))
        # order observations by the earliest turn they cite (stream order)
        order = {next(iter(t.cites)): t.timestamp for t in turns}
        obs.sort(key=lambda o: min(order.get(c, 10 ** 9) for c in o[1]))
        observations = [SFact(i, text, i, cites) for i, (text, cites) in enumerate(obs)]
        qs = []
        for q in x["qa"]:
            ev = q.get("evidence", [])
            if q.get("category") == 5 or len(ev) != 1:
                continue
            if ev[0] not in ids:
                dropped += 1
                continue
            qs.append({"question": q["question"], "evidence": ev[0], "category": q["category"]})
        convs.append({"cid": ci, "turns": turns, "obs": observations, "qs": qs})
    return convs, dropped


def ntok(s):
    return len(s.split())


def token_budget_recency(items, budget):
    """Most recent items whose total whitespace-token count fits the budget."""
    out, used = [], 0
    for it in reversed(items):
        c = ntok(it.content)
        if used + c > budget:
            break
        out.append(it)
        used += c
    return list(reversed(out))


def cites_any(items, evid):
    return int(any(evid in it.cites for it in items))


def run_cell(convs, retention, selection, k_mem, rng_seed, memory="turns", token_budgets=None):
    """Returns per-conversation lists of (retained, recalled) per question."""
    rng = random.Random(rng_seed)
    per_conv = {}
    for c in convs:
        stream = c["turns"] if memory == "turns" else c["obs"]
        if memory == "turns":
            buf = retain(retention, stream, k_mem, rng)
        else:
            buf = list(stream) if retention == "keep_all" else token_budget_recency(stream, token_budgets[c["cid"]])
        rows = []
        for q in c["qs"]:
            # oracle: an item citing the evidence turn ranks first
            req_ids = [it.fact_id for it in buf if q["evidence"] in it.cites]
            req = req_ids[0] if req_ids else -1
            chosen = select(selection, buf, q["question"], K_RETRIEVAL, req, rng)
            rows.append((cites_any(buf, q["evidence"]), cites_any(chosen, q["evidence"])))
        per_conv[c["cid"]] = rows
    return per_conv


def pooled(per_conv, idx):
    vals = [r[idx] for rows in per_conv.values() for r in rows]
    return sum(vals) / len(vals)


def boot_ci(per_conv, idx, seed=1):
    keys = list(per_conv)
    rng = random.Random(seed)
    stats = []
    for _ in range(N_BOOT):
        vals = []
        for _ in keys:
            vals.extend(r[idx] for r in per_conv[keys[rng.randrange(len(keys))]])
        stats.append(sum(vals) / len(vals))
    return [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))]


def paired_diff(a, b, seed=2):
    """Recall(a) - Recall(b), bootstrapping conversations (paired)."""
    keys = list(a)
    def d(ks):
        va = [r[1] for k in ks for r in a[k]]
        vb = [r[1] for k in ks for r in b[k]]
        return sum(va) / len(va) - sum(vb) / len(vb)
    rng = random.Random(seed)
    stats = [d([keys[rng.randrange(len(keys))] for _ in keys]) for _ in range(N_BOOT)]
    return {"diff": d(keys), "ci95": [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))]}


def rerank_pass(convs, retention, k_mem, rng_seed, needed):
    """Rebuild the buffers of run_cell(convs, retention, <rule>, k_mem, rng_seed) and, per
    question, the dense_rerank pool (the dense top RERANK_CANDIDATES). Adds every
    (question, turn) pair of each pool to `needed` and returns per-conversation rows of
    (evidence retained, evidence in pool) for the pool-recall diagnostic.

    The buffers are identical to run_cell's for any selection rule that does not draw
    from the random stream (dense, bm25, dense_rerank): both call retain() with a fresh
    generator per conversation loop in the same order, and nothing else consumes it.
    """
    rng = random.Random(rng_seed)
    per_conv = {}
    for c in convs:
        buf = retain(retention, c["turns"], k_mem, rng)
        rows = []
        for q in c["qs"]:
            pool = study.rerank_pool(buf, q["question"])
            needed.update((q["question"], it.content) for it in pool)
            rows.append((cites_any(buf, q["evidence"]), cites_any(pool, q["evidence"])))
        per_conv[c["cid"]] = rows
    return per_conv


def main():
    if OUT.exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    data = json.loads(DATA.read_text())
    convs, dropped = build(data)
    nq = sum(len(c["qs"]) for c in convs)
    print(f"{len(convs)} conversations, {nq} questions ({dropped} dropped: malformed evidence id)")

    from sentence_transformers import SentenceTransformer
    texts = sorted({t.content for c in convs for t in c["turns"]}
                   | {o.content for c in convs for o in c["obs"]}
                   | {q["question"] for c in convs for q in c["qs"]})
    model = SentenceTransformer(MODEL_NAME)
    vecs = model.encode(texts, normalize_embeddings=True, batch_size=64, show_progress_bar=False)
    study._EMB = {t: np.asarray(v, dtype=np.float32) for t, v in zip(texts, vecs)}
    print(f"encoded {len(texts)} texts", flush=True)

    # dense_rerank: collect the pairs every pool needs, score each once, in sorted order.
    import rerank_cache

    needed, pool_rows = set(), {}
    for K in K_GRID:
        for ret in RETENTIONS:
            pool_rows[(K, ret)] = rerank_pass(convs, ret, K, SEED, needed)
    pairs = sorted(needed)
    print(f"scoring {len(pairs)} (question, turn) pairs with {study.RERANK_MODEL}", flush=True)
    scores = []
    for i in range(0, len(pairs), RERANK_CHUNK):
        scores.extend(float(x) for x in rerank_cache.score_pairs(pairs[i:i + RERANK_CHUNK]))
        print(f"  {min(i + RERANK_CHUNK, len(pairs))}/{len(pairs)}", flush=True)
    study._RERANK = dict(zip(pairs, scores))

    out = {"config": {
        "dataset": "LoCoMo (locomo10.json, snap-research/locomo, CC BY-NC 4.0)",
        "n_conversations": len(convs), "n_questions": nq, "n_dropped_malformed_evidence": dropped,
        "question_filter": "categories 1-4, exactly one evidence turn",
        "turns_per_conversation": [len(c["turns"]) for c in convs],
        "observations_per_conversation": [len(c["obs"]) for c in convs],
        "k_grid": K_GRID, "k_headline": K_HEADLINE, "k_retrieval": K_RETRIEVAL,
        "dense_model": MODEL_NAME, "seed": SEED, "n_boot": N_BOOT,
        "independent_unit": "conversation (10); bootstrap over conversations",
        "metric": "evidence-turn recall within the selected top-k; retention = evidence turn in buffer",
        "selections": SELECTIONS,
        "dense_model_revision_loaded": rerank_cache.hub_revision(MODEL_NAME),
        "task3": dict(study.task3_settings(), cross_encoder_settings=rerank_cache.settings(),
                      n_rerank_pairs_scored=len(pairs)),
    }, "grid": {}, "contrasts": {}, "compressed": {}}

    cells = {}
    violations = []
    for K in K_GRID:
        out["grid"][str(K)] = {}
        for ret in RETENTIONS:
            out["grid"][str(K)][ret] = {}
            for sel in SELECTIONS:
                pc = run_cell(convs, ret, sel, K, SEED)
                cells[(K, ret, sel)] = pc
                rec, retn = pooled(pc, 1), pooled(pc, 0)
                if rec > retn + 1e-12:
                    violations.append([K, ret, sel])
                out["grid"][str(K)][ret][sel] = {"recall": rec, "recall_ci95": boot_ci(pc, 1),
                                                 "retention": retn}
            print(f"K={K:<4}{ret:<10}" + "".join(
                f"{out['grid'][str(K)][ret][s]['recall']*100:7.1f}" for s in SELECTIONS)
                + f"   ret={out['grid'][str(K)][ret]['oracle']['retention']*100:5.1f}", flush=True)
    out["ceiling_check"] = {"n_cells": len(K_GRID) * len(RETENTIONS) * len(SELECTIONS),
                            "violations": violations}
    assert not violations, violations

    for K in K_GRID:
        g = lambda r, s: cells[(K, r, s)]
        out["contrasts"][str(K)] = {
            "mixed_keepall_dense_vs_recency_recency": paired_diff(g("keep_all", "dense"), g("recency", "recency")),
            "access_keepall_dense_vs_recency_dense": paired_diff(g("keep_all", "dense"), g("recency", "dense")),
            "query_awareness_recency_dense_vs_recency_recency": paired_diff(g("recency", "dense"), g("recency", "recency")),
            "dense_vs_jaccard_keep_all": paired_diff(g("keep_all", "dense"), g("keep_all", "jaccard")),
            "dense_vs_oracle_recency": paired_diff(g("recency", "dense"), g("recency", "oracle")),
        }
        for name, a, b in study.TASK3_CONTRASTS:
            out["contrasts"][str(K)][name] = paired_diff(g(*a), g(*b))

    # Task 3: gap to oracle (oracle minus each selector) and the dense_rerank pool recall.
    out["gap_to_oracle"], out["rerank_pool_recall"] = {}, {}
    for K in K_GRID:
        out["gap_to_oracle"][str(K)], out["rerank_pool_recall"][str(K)] = {}, {}
        for ret in RETENTIONS:
            out["gap_to_oracle"][str(K)][ret] = {
                sel: paired_diff(cells[(K, ret, "oracle")], cells[(K, ret, sel)])
                for sel in SELECTIONS if sel != "oracle"
            }
            pr = pool_rows[(K, ret)]
            rr = cells[(K, ret, "dense_rerank")]
            # Same buffers as the grid: retention must match, and nothing outside the
            # pool can be recalled.
            assert all(a[0] == b[0] for cid in pr for a, b in zip(pr[cid], rr[cid])), (K, ret)
            assert all(b[1] <= a[1] for cid in pr for a, b in zip(pr[cid], rr[cid])), (K, ret)
            out["rerank_pool_recall"][str(K)][ret] = {
                "pool_recall": pooled(pr, 1), "pool_recall_ci95": boot_ci(pr, 1),
                "retention": pooled(pr, 0),
                "dense_rerank_recall": pooled(rr, 1),
                "lost_before_reranking": pooled(pr, 0) - pooled(pr, 1),
                "lost_in_reranking": pooled(pr, 1) - pooled(rr, 1),
            }

    # Compressed (observation) memory at matched token budget vs raw recency buffer
    for K in K_GRID:
        rng = random.Random(SEED)
        budgets = {c["cid"]: sum(ntok(t.content) for t in retain("recency", c["turns"], K, rng)) for c in convs}
        res = {"token_budget_per_conversation": budgets}
        for sel in ("dense", "jaccard", "oracle"):
            pc = run_cell(convs, "recency", sel, K, SEED, memory="obs", token_budgets=budgets)
            cells[(K, "obs_recency", sel)] = pc
            res[sel] = {"recall": pooled(pc, 1), "recall_ci95": boot_ci(pc, 1), "retention": pooled(pc, 0)}
        res["obs_minus_raw_dense"] = paired_diff(cells[(K, "obs_recency", "dense")], cells[(K, "recency", "dense")])
        res["n_observations_retained_mean"] = None
        out["compressed"][str(K)] = res
    pc_all = run_cell(convs, "keep_all", "oracle", 0, SEED, memory="obs", token_budgets=None)
    out["compressed"]["keep_all_evidence_coverage"] = {"retention": pooled(pc_all, 0), "ci95": boot_ci(pc_all, 0)}
    pc_all_dense = run_cell(convs, "keep_all", "dense", 0, SEED, memory="obs", token_budgets=None)
    out["compressed"]["keep_all_dense"] = {"recall": pooled(pc_all_dense, 1), "ci95": boot_ci(pc_all_dense, 1)}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "x") as fh:
        fh.write(json.dumps(out, indent=2))
    print(f"wrote {OUT}")
    for K in K_GRID:
        c = out["contrasts"][str(K)]
        print(f"K={K}: mixed {c['mixed_keepall_dense_vs_recency_recency']['diff']*100:+.1f}  "
              f"access {c['access_keepall_dense_vs_recency_dense']['diff']*100:+.1f}  "
              f"query {c['query_awareness_recency_dense_vs_recency_recency']['diff']*100:+.1f}  | "
              f"obs-raw(dense) {out['compressed'][str(K)]['obs_minus_raw_dense']['diff']*100:+.1f} "
              f"(obs ret {out['compressed'][str(K)]['oracle']['retention']*100:.1f} vs raw ret "
              f"{out['grid'][str(K)]['recency']['oracle']['retention']*100:.1f})")
    print("obs keep_all evidence coverage", out["compressed"]["keep_all_evidence_coverage"])


if __name__ == "__main__":
    main()
