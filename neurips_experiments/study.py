"""
Controlled study of memory selection under bounded capacity.

This harness is additive: it does not modify or overwrite any existing module or
result file. It exists because the original evaluation
(`run_baseline_comparison.py` + `baselines/stronger_baselines.py`) conflates two
distinct decisions and is not reproducible. Specifically, the original code:

  1. scores `required_fact_ids <= retrieved_ids`, i.e. RECALL of the required
     fact, while reporting it as "accuracy";
  2. gives the query-similarity and frequency baselines access to the entire
     episode history at query time while restricting recency/heuristic to a
     bounded buffer, so the capacity budget K is not comparable across methods;
  3. seeds nothing and regenerates fresh random episodes inside each method's
     loop, so methods are scored on different samples.

Here we separate the two decisions explicitly:

  RETENTION rule  - query-independent, applied online, enforces the budget K.
  SELECTION rule  - applied at query time to whatever survived retention.

A query-aware signal is only available to SELECTION, never to RETENTION, because
the query has not been observed when the retention decision is made. Crossing the
two factors makes the original comparison's confound visible: its "Embedding"
condition is (keep_all x jaccard) while its "Recency" condition is
(recency x recency).

All cells are evaluated on the SAME seeded episode set (paired design).
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Callable

TOKEN_RE = re.compile(r"[a-z0-9]+")

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "neurips"


_EMB: dict[str, "object"] | None = None


def _embeddings():
    """Lazily load the precomputed dense vectors, or None if absent.

    Built by `embed_cache.py` with sentence-transformers/all-mpnet-base-v2.
    Vectors are L2-normalized, so cosine similarity is a dot product. Keeping
    them in a cache file means the dense selection rule is deterministic and
    needs only numpy at evaluation time.
    """
    global _EMB
    if _EMB is None:
        path = RESULTS_DIR / "embeddings.npz"
        if not path.exists():
            _EMB = {}
        else:
            import numpy as np

            z = np.load(path, allow_pickle=True)
            _EMB = {t: v for t, v in zip(z["texts"], z["vectors"])}
    return _EMB


# dense_rerank selection rule: the dense rule's top RERANK_CANDIDATES items, reordered
# by a cross-encoder. The pool size is fixed here, before any grid is run with this
# rule, and is the same for every dataset and budget. The model is pinned to an exact
# Hub commit; `rerank_cache.py` computes the scores and records the revision.
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
RERANK_CANDIDATES = 20

_RERANK: dict[tuple[str, str], float] | None = None


def _rerank_scores() -> dict[tuple[str, str], float]:
    """Lazily load the precomputed cross-encoder scores, keyed by (query, text).

    Built by `rerank_cache.py` for every (query, fact) pair the synthetic environment
    can emit, mirroring `_embeddings()`: with the scores in a cache file the
    dense_rerank rule is deterministic and needs only numpy at evaluation time. The
    SQuAD and LoCoMo scripts fill `_RERANK` themselves, as they do `_EMB`.

    Unlike the dense cache, a missing or mismatched file is an error rather than a
    reason to skip the rule: scores from another model revision must not be mixed in.
    """
    global _RERANK
    if _RERANK is None:
        path = RESULTS_DIR / "rerank_scores.npz"
        meta_path = RESULTS_DIR / "rerank_scores_meta.json"
        if not path.exists() or not meta_path.exists():
            raise FileNotFoundError(
                f"{path} or its meta file is missing; build it with "
                "neurips_experiments/rerank_cache.py"
            )
        meta = json.loads(meta_path.read_text())
        if (meta.get("model"), meta.get("revision")) != (RERANK_MODEL, RERANK_REVISION):
            raise RuntimeError(
                f"{path} was built with {meta.get('model')}@{meta.get('revision')}, "
                f"but study.py pins {RERANK_MODEL}@{RERANK_REVISION}"
            )
        import numpy as np

        z = np.load(path)
        # Read each array once: indexing `z[...]` decompresses the member every time.
        queries, texts, table = z["queries"], z["texts"], z["scores"]
        assert table.shape == (len(queries), len(texts)), table.shape
        _RERANK = {
            (str(q), str(t)): float(table[i, j])
            for i, q in enumerate(queries)
            for j, t in enumerate(texts)
        }
    return _RERANK


def tokenize(text: str) -> set[str]:
    """Lowercase alphanumeric tokenization, shared by the environment, the
    selection rules and the metrics so that no rule benefits from a punctuation
    artifact."""
    return set(TOKEN_RE.findall(text.lower()))


def token_list(text: str) -> list[str]:
    """The same tokens as `tokenize`, in order and with repeats kept. BM25 scores term
    frequency, which a set would discard; the token definition itself is identical."""
    return TOKEN_RE.findall(text.lower())


# BM25 selection rule: rank_bm25.BM25Okapi with the library's default parameters,
# passed explicitly so a change of defaults cannot move a result. Version pinned in
# requirements.txt.
BM25_PARAMS = {"k1": 1.5, "b": 0.75, "epsilon": 0.25}


# --------------------------------------------------------------------------
# Environment
# --------------------------------------------------------------------------

# Every fact, relevant or distractor, has the identical surface form
# "The <slot> is <value>." so that distractors are not lexically marked. Slots
# are drawn without replacement within an episode, so a query naming a slot
# identifies exactly one fact.
SLOT_POOLS: dict[str, list[str]] = {
    "identifier": ["token", "code", "key", "secret", "password", "badge", "handle", "serial"],
    "attribute": ["color", "size", "status", "level", "count", "category", "shape", "weight"],
    "event": ["task", "operation", "procedure", "transaction", "query", "request", "job", "upload"],
    "distractor": ["sky", "grass", "ocean", "mountain", "desert", "forest", "river", "cloud"],
}
VALUE_POOLS: dict[str, list[str]] = {
    "identifier": ["orchid", "amber", "silver", "golden", "crimson", "azure", "cobalt", "ivory"],
    "attribute": ["red", "large", "active", "high", "five", "primary", "narrow", "heavy"],
    "event": ["started", "completed", "initiated", "triggered", "executed", "processed", "queued", "retried"],
    "distractor": ["blue", "green", "vast", "steep", "dry", "dense", "wide", "grey"],
}

RELEVANT_TYPES = ("identifier", "attribute", "event")

# The uninformative query names a slot ("value") that appears in no fact. It
# differs from the informative query by exactly one token, so the manipulation is
# query informativeness and nothing else.
UNINFORMATIVE_SLOT = "value"


# The original generator prefixed every distractor with the literal string
# "Distraction fact:", which lexically marks distractors and lets any
# overlap-based scorer filter them without doing query matching at all. We make
# that a controlled factor rather than a hidden property of the benchmark.
DISTRACTOR_MARKER = "Distraction fact:"


@dataclass
class Fact:
    fact_id: int
    slot: str
    value: str
    fact_type: str
    timestamp: int
    marked: bool = False

    @property
    def content(self) -> str:
        base = f"The {self.slot} is {self.value}."
        if self.marked and self.fact_type == "distractor":
            return f"{DISTRACTOR_MARKER} {base}"
        return base


@dataclass
class Question:
    question_id: int
    required_fact_id: int
    slot: str
    answer: str

    def text(self, informative: bool) -> str:
        slot = self.slot if informative else UNINFORMATIVE_SLOT
        return f"What is the {slot}?"


@dataclass
class Episode:
    episode_id: int
    facts: list[Fact]
    questions: list[Question]


def generate_episode(
    episode_id: int,
    rng: random.Random,
    num_facts: int = 10,
    num_questions: int = 2,
    distractor_density: float = 0.3,
    marked_distractors: bool = False,
) -> Episode:
    """Generate one episode with unique slots and uniform surface form."""
    num_distractors = round(num_facts * distractor_density)
    num_relevant = num_facts - num_distractors
    assert num_relevant >= num_questions, (
        f"need at least {num_questions} relevant facts, got {num_relevant}"
    )

    types = ["distractor"] * num_distractors
    for i in range(num_relevant):
        types.append(RELEVANT_TYPES[i % len(RELEVANT_TYPES)])
    rng.shuffle(types)

    used: dict[str, list[str]] = {k: list(v) for k, v in SLOT_POOLS.items()}
    for pool in used.values():
        rng.shuffle(pool)

    facts: list[Fact] = []
    for i, ftype in enumerate(types):
        slot = used[ftype].pop()
        value = rng.choice(VALUE_POOLS[ftype])
        facts.append(
            Fact(
                fact_id=i, slot=slot, value=value, fact_type=ftype, timestamp=i,
                marked=marked_distractors,
            )
        )

    slots_seen = [f.slot for f in facts]
    assert len(set(slots_seen)) == len(slots_seen), "slots must be unique within an episode"

    relevant = [f for f in facts if f.fact_type != "distractor"]
    chosen = rng.sample(relevant, num_questions)
    questions = [
        Question(question_id=j, required_fact_id=f.fact_id, slot=f.slot, answer=f.value)
        for j, f in enumerate(chosen)
    ]
    return Episode(episode_id=episode_id, facts=facts, questions=questions)


def generate_episode_set(
    n_episodes: int,
    seed: int,
    num_facts: int = 10,
    num_questions: int = 2,
    distractor_density: float = 0.3,
    marked_distractors: bool = False,
) -> list[Episode]:
    rng = random.Random(seed)
    episodes = [
        generate_episode(
            i, rng, num_facts, num_questions, distractor_density, marked_distractors
        )
        for i in range(n_episodes)
    ]
    assert len({e.episode_id for e in episodes}) == n_episodes, "episode ids must be unique"
    return episodes


# --------------------------------------------------------------------------
# Retention rules (query-independent, online, enforce budget K)
# --------------------------------------------------------------------------

def retain(rule: str, facts: list[Fact], k: int, rng: random.Random) -> list[Fact]:
    """Return the contents of the memory buffer after streaming `facts` under
    `rule` with capacity `k`. `keep_all` is the unbounded reference condition."""
    if rule == "keep_all":
        return list(facts)

    buf: list[Fact] = []
    counts: Counter[str] = Counter()

    for fact in facts:
        if rule == "recency":
            admit = True
        elif rule == "random":
            admit = rng.random() < 0.5
        elif rule == "type_oracle":
            # Reads the generator's ground-truth label; reported as privileged.
            admit = fact.fact_type != "distractor"
        elif rule == "frequency":
            admit = True
        else:
            raise ValueError(f"unknown retention rule: {rule}")

        if not admit:
            continue

        counts.update(tokenize(fact.content))
        buf.append(fact)

        if len(buf) > k:
            if rule == "frequency":
                # Evict the fact whose tokens are rarest in the stream so far.
                # Ties evict the OLDEST, i.e. the rule falls back to FIFO when
                # frequency carries no signal. This matters: in this environment
                # token frequencies are near-uniform, so the tie-break dominates.
                def score(f: Fact) -> tuple[float, int]:
                    toks = tokenize(f.content)
                    return (sum(counts[t] for t in toks) / len(toks), f.timestamp)

                buf.remove(min(buf, key=score))
            else:
                buf.pop(0)  # FIFO

        assert len(buf) <= k, "retention must respect the capacity budget"

    return buf


# --------------------------------------------------------------------------
# Selection rules (query-time, pick top-k from retained candidates)
# --------------------------------------------------------------------------

def rerank_pool(candidates: list[Fact], query: str) -> list[Fact]:
    """The items the dense_rerank rule hands to the cross-encoder: the dense rule's
    top RERANK_CANDIDATES (all candidates if there are fewer). Exposed so that a script
    precomputing cross-encoder scores scores exactly the pairs the rule will look up."""
    return select("dense", candidates, query, RERANK_CANDIDATES, -1, random.Random(0))


def select(
    rule: str,
    candidates: list[Fact],
    query: str,
    k: int,
    required_fact_id: int,
    rng: random.Random,
) -> list[Fact]:
    if not candidates:
        return []

    if rule == "random":
        ranked = rng.sample(candidates, len(candidates))
    elif rule == "recency":
        ranked = sorted(candidates, key=lambda f: -f.timestamp)
    elif rule == "jaccard":
        q = tokenize(query)

        def jac(f: Fact) -> tuple[float, int]:
            t = tokenize(f.content)
            union = len(q | t)
            return (len(q & t) / union if union else 0.0, f.timestamp)

        ranked = sorted(candidates, key=jac, reverse=True)
    elif rule == "dense":
        emb = _embeddings()
        qv = emb[query]

        def cos(f: Fact) -> tuple[float, int]:
            # Vectors are pre-normalized, so the dot product is the cosine.
            return (float(qv @ emb[f.content]), f.timestamp)

        ranked = sorted(candidates, key=cos, reverse=True)
    elif rule == "bm25":
        # Okapi BM25 over the retained candidates only: document frequencies and the
        # average length come from the buffer, never from evicted items, so the rule
        # sees exactly what the other selection rules see. Ties (including the
        # all-zero case of a query with no lexical overlap) go to the most recent
        # item, as in the Jaccard rule.
        # Two properties of rank_bm25 0.2.2 worth knowing when reading results: a
        # term present in more than half of the candidates gets a floored weight of
        # epsilon * (mean IDF) instead of its negative IDF, and with only two
        # candidates every IDF is <= 0, so the ranking is uninformative (harmless
        # in the grids here, where the retrieval budget then covers the buffer).
        from rank_bm25 import BM25Okapi

        scores = BM25Okapi(
            [token_list(f.content) for f in candidates], **BM25_PARAMS
        ).get_scores(token_list(query))
        scores = [float(x) for x in scores]
        assert all(x == x and abs(x) != float("inf") for x in scores), (
            "BM25 produced a non-finite score (a candidate with no tokens?)"
        )
        order = sorted(
            range(len(candidates)),
            key=lambda i: (scores[i], candidates[i].timestamp),
            reverse=True,
        )
        ranked = [candidates[i] for i in order]
    elif rule == "dense_rerank":
        # Two stages. First the dense rule, unchanged, picks its top
        # RERANK_CANDIDATES; then a cross-encoder scores each (query, item) pair and
        # the pool is reordered by that score alone (the dense score is discarded).
        # Ties go to the most recent item. An item outside the pool cannot be
        # returned, so this rule is capped by the dense rule's recall at
        # RERANK_CANDIDATES as well as by retention.
        assert k <= RERANK_CANDIDATES, "retrieval budget exceeds the rerank pool"
        scores = _rerank_scores()
        ranked = sorted(
            rerank_pool(candidates, query),
            key=lambda f: (scores[(query, f.content)], f.timestamp),
            reverse=True,
        )
    elif rule == "oracle":
        ranked = sorted(
            candidates, key=lambda f: (f.fact_id == required_fact_id, f.timestamp), reverse=True
        )
    else:
        raise ValueError(f"unknown selection rule: {rule}")

    out = ranked[:k]
    assert len(out) <= k, "selection must respect the retrieval budget"
    return out


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------

RETENTION_RULES = ["keep_all", "recency", "random", "frequency", "type_oracle"]
SELECTION_RULES = ["random", "recency", "jaccard", "dense", "oracle"]

if not (RESULTS_DIR / "embeddings.npz").exists():  # dense rule is optional
    SELECTION_RULES = [r for r in SELECTION_RULES if r != "dense"]

# The two Task 3 rules (design/prespec_task3_selection.md). Kept out of SELECTION_RULES,
# which other scripts and the invariant tests read as the committed 5-rule grid; the Task 3
# grids append these as extra columns. Every cell seeds its own generator, so the extra
# columns do not move any existing cell.
TASK3_SELECTION_RULES = ["bm25", "dense_rerank"]

# Task 3 contrasts, as (name, (retention, selection), (retention, selection)): a - b.
TASK3_CONTRASTS = [
    ("bm25_vs_jaccard_given_keep_all", ("keep_all", "bm25"), ("keep_all", "jaccard")),
    ("bm25_vs_jaccard_given_recency_buffer", ("recency", "bm25"), ("recency", "jaccard")),
    ("dense_rerank_vs_dense_given_keep_all", ("keep_all", "dense_rerank"), ("keep_all", "dense")),
    ("dense_rerank_vs_dense_given_recency_buffer", ("recency", "dense_rerank"), ("recency", "dense")),
]


def task3_settings() -> dict:
    """The Task 3 rule settings and library versions, recorded in each output file."""
    import importlib.metadata as md

    return {
        "prespec": "design/prespec_task3_selection.md",
        "predictions": "neurips_experiments/PREDICTIONS_2026-12.md (Task 3 section)",
        "new_selection_rules": TASK3_SELECTION_RULES,
        "bm25": dict(BM25_PARAMS, library="rank_bm25.BM25Okapi",
                     rank_bm25=md.version("rank-bm25"),
                     corpus="retained candidates only", tie_break="most recent item"),
        "dense_rerank": {"cross_encoder": RERANK_MODEL, "revision": RERANK_REVISION,
                         "rerank_candidates": RERANK_CANDIDATES,
                         "first_stage": "dense (all-mpnet-base-v2 cosine)",
                         "tie_break": "most recent item"},
        "numpy": md.version("numpy"),
    }


@dataclass
class Record:
    episode_id: int
    question_id: int
    retention: str
    selection: str
    informative: bool
    k_memory: int
    k_retrieval: int
    distractor_density: float
    required_fact_id: int
    retained_ids: list[int]
    selected_ids: list[int]
    retained: int          # required fact survived retention
    recalled: int          # required fact present in the selected top-k
    delay: int             # number of facts observed after the required fact


def run_cell(
    episodes: list[Episode],
    retention: str,
    selection: str,
    informative: bool,
    k_memory: int,
    k_retrieval: int,
    distractor_density: float,
    seed: int,
) -> list[Record]:
    rng = random.Random(seed)
    records: list[Record] = []

    for ep in episodes:
        buf = retain(retention, ep.facts, k_memory, rng)
        buf_ids = [f.fact_id for f in buf]
        valid_ids = {f.fact_id for f in ep.facts}
        assert set(buf_ids) <= valid_ids, "retained ids must exist in the episode"

        for q in ep.questions:
            assert q.required_fact_id in valid_ids, "required fact must exist"
            sel = select(selection, buf, q.text(informative), k_retrieval, q.required_fact_id, rng)
            sel_ids = [f.fact_id for f in sel]
            n_after = len(ep.facts) - 1 - q.required_fact_id
            records.append(
                Record(
                    episode_id=ep.episode_id,
                    question_id=q.question_id,
                    retention=retention,
                    selection=selection,
                    informative=informative,
                    k_memory=k_memory,
                    k_retrieval=k_retrieval,
                    distractor_density=distractor_density,
                    required_fact_id=q.required_fact_id,
                    retained_ids=buf_ids,
                    selected_ids=sel_ids,
                    retained=int(q.required_fact_id in buf_ids),
                    recalled=int(q.required_fact_id in sel_ids),
                    delay=n_after,
                )
            )
    return records


# --------------------------------------------------------------------------
# Statistics -- the episode is the independent unit, not the question
# --------------------------------------------------------------------------

def _by_episode(records: list[Record], field_name: str) -> dict[int, list[int]]:
    out: dict[int, list[int]] = {}
    for r in records:
        out.setdefault(r.episode_id, []).append(getattr(r, field_name))
    return out


def mean_rate(records: list[Record], field_name: str = "recalled") -> float:
    vals = [getattr(r, field_name) for r in records]
    return sum(vals) / len(vals) if vals else 0.0


def bootstrap_ci(
    records: list[Record], field_name: str = "recalled", n_boot: int = 2000, seed: int = 12345
) -> tuple[float, float]:
    """Percentile bootstrap resampling EPISODES (questions within an episode are
    correlated and are not independent samples)."""
    grouped = _by_episode(records, field_name)
    keys = list(grouped)
    if not keys:
        return (0.0, 0.0)
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        vals: list[int] = []
        for _ in range(len(keys)):
            vals.extend(grouped[keys[rng.randrange(len(keys))]])
        means.append(sum(vals) / len(vals))
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[int(0.975 * n_boot) - 1]
    return (lo, hi)


def paired_bootstrap_diff(
    a: list[Record], b: list[Record], n_boot: int = 2000, seed: int = 12345
) -> tuple[float, float, float]:
    """Paired difference (a - b) in recall, resampling shared episodes.
    Returns (point estimate, ci_low, ci_high)."""
    ga, gb = _by_episode(a, "recalled"), _by_episode(b, "recalled")
    keys = sorted(set(ga) & set(gb))
    point = mean_rate(a) - mean_rate(b)
    rng = random.Random(seed)
    diffs = []
    for _ in range(n_boot):
        va: list[int] = []
        vb: list[int] = []
        for _ in range(len(keys)):
            kk = keys[rng.randrange(len(keys))]
            va.extend(ga[kk])
            vb.extend(gb[kk])
        diffs.append(sum(va) / len(va) - sum(vb) / len(vb))
    diffs.sort()
    return (point, diffs[int(0.025 * n_boot)], diffs[int(0.975 * n_boot) - 1])


# --------------------------------------------------------------------------
# Experiments
# --------------------------------------------------------------------------

SEED = 20260829
N_EPISODES = 300
K_MEMORY = 5
K_RETRIEVAL = 3
DISTRACTOR_DENSITY = 0.3

CONFIG = {
    "experiment_name": "memory_selection_under_bounded_capacity",
    "research_question": (
        "Does query-aware memory selection improve required-fact recall under a bounded "
        "memory budget, and how much of any apparent advantage is attributable to "
        "query-time access to the full history rather than to query awareness?"
    ),
    "seed": SEED,
    "n_episodes": N_EPISODES,
    "num_facts": 10,
    "num_questions": 2,
    "k_memory": K_MEMORY,
    "k_retrieval": K_RETRIEVAL,
    "distractor_density": DISTRACTOR_DENSITY,
    "metric": "recall of the required fact within the selected top-k",
    "independent_unit": "episode",
    "llm": "none (no model is queried; the metric is purely retrieval-side)",
}


# Output of the Task 3 rerun. The committed study_results.json / per_question_records.jsonl
# came from the 5-rule grid and are never overwritten: files are opened with mode "x".
OUT_SUMMARY = RESULTS_DIR / "study_results_task3.json"
OUT_RECORDS = RESULTS_DIR / "per_question_records_task3.jsonl"


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for path in (OUT_SUMMARY, OUT_RECORDS):
        if path.exists():
            raise SystemExit(f"refusing to overwrite {path}")
    selections = SELECTION_RULES + TASK3_SELECTION_RULES
    episodes = generate_episode_set(
        N_EPISODES, SEED, distractor_density=DISTRACTOR_DENSITY
    )
    all_records: list[Record] = []
    out: dict = {"config": CONFIG}

    # --- E1: retention x selection matrix, under both query conditions -------
    matrix: dict = {}
    for informative in (True, False):
        key = "informative" if informative else "uninformative"
        matrix[key] = {}
        for ret in RETENTION_RULES:
            matrix[key][ret] = {}
            for sel in selections:
                recs = run_cell(
                    episodes, ret, sel, informative, K_MEMORY, K_RETRIEVAL,
                    DISTRACTOR_DENSITY, SEED,
                )
                all_records.extend(recs)
                lo, hi = bootstrap_ci(recs)
                matrix[key][ret][sel] = {
                    "recall": mean_rate(recs),
                    "ci95": [lo, hi],
                    "retention_rate": mean_rate(recs, "retained"),
                    "n_questions": len(recs),
                    "n_episodes": len({r.episode_id for r in recs}),
                }
    out["retention_selection_matrix"] = matrix

    # --- E2: decisive contrasts (paired, same episodes) ---------------------
    def cell(ret: str, sel: str, informative: bool = True) -> list[Record]:
        return run_cell(
            episodes, ret, sel, informative, K_MEMORY, K_RETRIEVAL,
            DISTRACTOR_DENSITY, SEED,
        )

    contrasts = {
        # Does query awareness help once access is held fixed?
        "jaccard_vs_recency_given_keep_all": paired_bootstrap_diff(
            cell("keep_all", "jaccard"), cell("keep_all", "recency")),
        "jaccard_vs_recency_given_recency_buffer": paired_bootstrap_diff(
            cell("recency", "jaccard"), cell("recency", "recency")),
        # How much of the original comparison's gap is access, not query awareness?
        "access_effect_on_jaccard": paired_bootstrap_diff(
            cell("keep_all", "jaccard"), cell("recency", "jaccard")),
        # The original comparison's actual contrast (mixed cells).
        "original_style_embedding_vs_recency": paired_bootstrap_diff(
            cell("keep_all", "jaccard"), cell("recency", "recency")),
        # Query informativeness manipulation, access held fixed.
        "jaccard_informative_vs_uninformative_keep_all": paired_bootstrap_diff(
            cell("keep_all", "jaccard", True), cell("keep_all", "jaccard", False)),
        "jaccard_informative_vs_uninformative_recency_buffer": paired_bootstrap_diff(
            cell("recency", "jaccard", True), cell("recency", "jaccard", False)),
    }
    if "dense" in SELECTION_RULES:
        contrasts.update({
            # Does a dense retriever beat the lexical one at the selection stage?
            "dense_vs_jaccard_given_keep_all": paired_bootstrap_diff(
                cell("keep_all", "dense"), cell("keep_all", "jaccard")),
            "dense_vs_jaccard_given_recency_buffer": paired_bootstrap_diff(
                cell("recency", "dense"), cell("recency", "jaccard")),
            # The claim under test: a strictly better selector cannot exceed what
            # retention kept, so this contrast should be ~0 despite dense being a
            # much stronger scorer.
            "dense_vs_oracle_given_recency_buffer": paired_bootstrap_diff(
                cell("recency", "dense"), cell("recency", "oracle")),
            "dense_vs_oracle_given_type_oracle_buffer": paired_bootstrap_diff(
                cell("type_oracle", "dense"), cell("type_oracle", "oracle")),
            # Dense under uninformative queries: unlike Jaccard it does not tie
            # exactly, so it can still rank -- but on what basis?
            "dense_informative_vs_uninformative_keep_all": paired_bootstrap_diff(
                cell("keep_all", "dense", True), cell("keep_all", "dense", False)),
        })
    for name, a, b in TASK3_CONTRASTS:
        contrasts[name] = paired_bootstrap_diff(cell(*a), cell(*b))
    out["contrasts"] = {
        k: {"diff": d, "ci95": [lo, hi]} for k, (d, lo, hi) in contrasts.items()
    }

    # --- Task 3: gap to oracle, oracle minus each selector, informative queries, K=5.
    gaps: dict = {}
    for ret in RETENTION_RULES:
        gaps[ret] = {}
        for sel in selections:
            if sel == "oracle":
                continue
            d, lo, hi = paired_bootstrap_diff(cell(ret, "oracle"), cell(ret, sel))
            gaps[ret][sel] = {"gap": d, "ci95": [lo, hi]}
    out["gap_to_oracle"] = gaps
    out["task3"] = task3_settings()

    # --- Ceiling check: recall can never exceed the retention rate. Verified
    # --- empirically across every cell rather than merely asserted in prose.
    violations = []
    for cond, rows in matrix.items():
        for ret, cols in rows.items():
            ceiling = cols["oracle"]["retention_rate"]
            for sel, c in cols.items():
                if c["recall"] > ceiling + 1e-12:
                    violations.append([cond, ret, sel, c["recall"], ceiling])
    out["ceiling_check"] = {
        "rule": "recall <= retention_rate for every (condition, retention, selection) cell",
        "n_cells": sum(len(c) for r in matrix.values() for c in r.values()),
        "violations": violations,
    }
    assert not violations, f"selection exceeded its retention ceiling: {violations}"

    # --- E3: memory budget sweep -------------------------------------------
    budget = {}
    for k_mem in (2, 3, 5, 10, 20):
        budget[k_mem] = {}
        for ret in RETENTION_RULES:
            budget[k_mem][ret] = {}
            for sel in selections:
                recs = run_cell(
                    episodes, ret, sel, True, k_mem, K_RETRIEVAL,
                    DISTRACTOR_DENSITY, SEED,
                )
                lo, hi = bootstrap_ci(recs)
                budget[k_mem][ret][sel] = {
                    "recall": mean_rate(recs),
                    "ci95": [lo, hi],
                    "retention_rate": mean_rate(recs, "retained"),
                }
    out["budget_sweep"] = budget

    # --- E4: distractor density sweep --------------------------------------
    density = {}
    for dens in (0.1, 0.3, 0.5, 0.7):
        eps = generate_episode_set(N_EPISODES, SEED, distractor_density=dens)
        density[dens] = {}
        for ret in RETENTION_RULES:
            density[dens][ret] = {}
            for sel in selections:
                recs = run_cell(
                    eps, ret, sel, True, K_MEMORY, K_RETRIEVAL, dens, SEED
                )
                lo, hi = bootstrap_ci(recs)
                density[dens][ret][sel] = {
                    "recall": mean_rate(recs),
                    "ci95": [lo, hi],
                    "retention_rate": mean_rate(recs, "retained"),
                }
    out["distractor_sweep"] = density

    # --- E5: delay analysis, computed from the E1 records (no extra runs) ---
    delay: dict = {}
    for ret in RETENTION_RULES:
        delay[ret] = {}
        for sel in selections:
            recs = [
                r for r in all_records
                if r.retention == ret and r.selection == sel
                and r.informative and r.k_memory == K_MEMORY
            ]
            buckets: dict[str, list[Record]] = {"0-2": [], "3-5": [], "6-9": []}
            for r in recs:
                b = "0-2" if r.delay <= 2 else ("3-5" if r.delay <= 5 else "6-9")
                buckets[b].append(r)
            delay[ret][sel] = {
                b: {
                    "recall": mean_rate(v),
                    "retention_rate": mean_rate(v, "retained"),
                    "n": len(v),
                }
                for b, v in buckets.items() if v
            }
    out["delay_analysis"] = delay

    # --- E6: is the apparent query-awareness gain an artifact of lexically ---
    # --- marked distractors? Reproduces the original benchmark's mechanism. --
    marked_eps = generate_episode_set(
        N_EPISODES, SEED, distractor_density=DISTRACTOR_DENSITY, marked_distractors=True
    )
    marker: dict = {}
    for label, eps in (("unmarked", episodes), ("marked", marked_eps)):
        marker[label] = {}
        for informative in (True, False):
            ckey = "informative" if informative else "uninformative"
            marker[label][ckey] = {}
            for ret in ("keep_all", "recency"):
                marker[label][ckey][ret] = {}
                for sel in ("recency", "jaccard", "oracle"):
                    recs = run_cell(
                        eps, ret, sel, informative, K_MEMORY, K_RETRIEVAL,
                        DISTRACTOR_DENSITY, SEED,
                    )
                    lo, hi = bootstrap_ci(recs)
                    marker[label][ckey][ret][sel] = {
                        "recall": mean_rate(recs),
                        "ci95": [lo, hi],
                        "retention_rate": mean_rate(recs, "retained"),
                    }
    out["distractor_marking"] = marker

    # The single number that explains the original benchmark: under
    # uninformative queries, does marking distractors alone recreate a
    # query-similarity advantage?
    out["marking_artifact_contrast"] = {}
    for ret in ("keep_all", "recency"):
        d, lo, hi = paired_bootstrap_diff(
            run_cell(marked_eps, ret, "jaccard", False, K_MEMORY, K_RETRIEVAL,
                     DISTRACTOR_DENSITY, SEED),
            run_cell(episodes, ret, "jaccard", False, K_MEMORY, K_RETRIEVAL,
                     DISTRACTOR_DENSITY, SEED),
        )
        out["marking_artifact_contrast"][ret] = {"diff": d, "ci95": [lo, hi]}

    with open(OUT_SUMMARY, "x") as f:
        json.dump(out, f, indent=2)

    with open(OUT_RECORDS, "x") as f:
        for r in all_records:
            f.write(json.dumps(asdict(r)) + "\n")

    print(f"wrote {OUT_SUMMARY}")
    print(f"wrote {OUT_RECORDS} ({len(all_records)} records)")


if __name__ == "__main__":
    main()
