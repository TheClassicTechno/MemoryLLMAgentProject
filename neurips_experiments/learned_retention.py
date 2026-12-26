"""Query-blind retention rules that read the item (design: results/learned/prespec/L1_learned_retention.md).

Every rule here is called as rule(turns, K) and returns the retained turns in arrival order.
No rule receives a question or evidence ids; tests/test_learned_retention.py checks the
signatures.

A learned rule gives each turn a score that never changes after the turn arrives. Keeping the
K highest-scoring turns (ties -> the more recent turn) is then the same buffer as the online rule
"on arrival, evict the lowest-scoring item" (also tested), so the rules are genuinely online.

Features of a turn (all visible when it arrives):
  the all-mpnet-base-v2 embedding of the rendered text "role: content" (768-d, normalized),
  a role indicator (1 if the rendered text starts with "user:"), and log(1 + #words).
"""
from __future__ import annotations

import math
from typing import Callable, Dict, List, Sequence

import numpy as np


def is_user(turn) -> int:
    return int(turn.content.startswith("user:"))


def n_words(turn) -> int:
    return len(turn.content.split())


def features(turns: Sequence, emb: Dict[str, np.ndarray]) -> np.ndarray:
    """[n_turns, 770] float32: embedding, role indicator, log(1 + words)."""
    x = np.empty((len(turns), 770), dtype=np.float32)
    for i, t in enumerate(turns):
        x[i, :768] = emb[t.content]
        x[i, 768] = is_user(t)
        x[i, 769] = math.log1p(n_words(t))
    return x


def topk_by_score(turns: Sequence, scores: Sequence[float], K: int) -> List:
    """Keep the K highest scores; ties go to the more recent turn. Arrival order is kept."""
    order = sorted(range(len(turns)), key=lambda i: (scores[i], turns[i].timestamp), reverse=True)
    keep = set(order[:K])
    return [t for i, t in enumerate(turns) if i in keep]


def online_evict(turns: Sequence, scores: Sequence[float], K: int) -> List:
    """Reference online implementation: on arrival, evict the lowest (score, timestamp)."""
    buf: List[int] = []
    for i in range(len(turns)):
        buf.append(i)
        if len(buf) > K:
            buf.remove(min(buf, key=lambda j: (scores[j], turns[j].timestamp)))
    return [turns[i] for i in sorted(buf)]


def user_recency(turns: Sequence, K: int) -> List:
    """B4: the K most recent user turns; spare slots go to the most recent assistant turns."""
    scores = [float(is_user(t)) for t in turns]
    return topk_by_score(turns, scores, K)


class ScoreRule:
    """A fitted scorer turned into a retention rule: rule(turns, K)."""

    def __init__(self, score_fn: Callable[[Sequence], np.ndarray], name: str):
        self._score = score_fn
        self.name = name

    def __call__(self, turns: Sequence, K: int) -> List:
        return topk_by_score(turns, list(self._score(turns)), K)


def logistic_rule(model, emb) -> ScoreRule:
    """L1: decision_function (the logit) of a fitted sklearn LogisticRegression."""
    return ScoreRule(lambda turns: model.decision_function(features(turns, emb)), "logistic")


def mlp_rule(model, emb) -> ScoreRule:
    """L2: positive-class probability of a fitted sklearn MLPClassifier."""
    return ScoreRule(lambda turns: model.predict_proba(features(turns, emb))[:, 1], "mlp")


def hybrid_rule(model, emb, lam: float) -> ScoreRule:
    """L3: logit + lam * t / 100, t the arrival index (timestamp). Stream length is not used."""
    def score(turns):
        z = model.decision_function(features(turns, emb))
        return z + lam * np.array([t.timestamp for t in turns], dtype=float) / 100.0
    return ScoreRule(score, f"hybrid_lam{lam}")
