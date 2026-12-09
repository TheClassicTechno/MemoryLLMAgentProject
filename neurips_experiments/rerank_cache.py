"""Precompute cross-encoder relevance scores for the `dense_rerank` selection rule.

The counterpart of `embed_cache.py`. The synthetic environment's fact and query strings
are a closed, enumerable set, so every (query, fact) pair is scored once here and cached;
`study.py` then needs only numpy to run the rule, and the result does not depend on
loading a model at evaluation time.

Model: study.RERANK_MODEL at the exact Hub commit study.RERANK_REVISION. Scores are the
model's raw relevance logit (no sigmoid, which would saturate and create ties), computed
on CPU in float32. The revision, library versions and settings are written next to the
scores; `study.py` refuses a cache whose recorded revision differs from the pinned one.

Needs sentence-transformers; `study.py` does not. Run from the repo root:

    .venv/bin/python neurips_experiments/rerank_cache.py

`score_pairs` is also what the SQuAD and LoCoMo scripts should call to score the pairs
returned by `study.rerank_pool`, so that every dataset uses the same model and settings.
"""
from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from embed_cache import all_strings  # noqa: E402
from study import (  # noqa: E402
    RERANK_CANDIDATES,
    RERANK_MODEL,
    RERANK_REVISION,
    RESULTS_DIR,
)

DEVICE = "cpu"
BATCH_SIZE = 64
MAX_LENGTH = 512

_MODEL = None

# Checked every time the model is loaded (see `_self_check`).
PROBE_PAIRS = [
    ("What is the capital of France?", "Paris is the capital of France."),
    ("What is the capital of France?", "The train to Lyon leaves at noon."),
    ("What is the token?", "The token is orchid."),
    ("What is the token?", "The sky is blue."),
    ("Who wrote the report?", "Dana: I finished writing the report last night."),
    ("Who wrote the report?", "Sam: The weather was awful all week."),
]
FLOAT64_TOLERANCE = 1e-3


def _model():
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import CrossEncoder

        model = CrossEncoder(
            RERANK_MODEL, revision=RERANK_REVISION, device=DEVICE, max_length=MAX_LENGTH
        )
        model.model.eval()
        # safetensors memory-maps the weights at whatever offset the file's header
        # leaves them. For this checkpoint that offset is not a multiple of 4, and on
        # macOS 26.1 with torch 2.8.0 (Accelerate BLAS) a float32 matmul against such
        # an unaligned weight returns NaN or garbage: every score came back NaN.
        # Copying each tensor moves it to an aligned buffer; the values are unchanged.
        for t in list(model.model.parameters()) + list(model.model.buffers()):
            t.data = t.data.clone()
        _self_check(model)
        _MODEL = model
    return _MODEL


def _predict(model, pairs) -> np.ndarray:
    import torch

    return np.asarray(model.predict(
        list(pairs), batch_size=BATCH_SIZE, show_progress_bar=False,
        activation_fn=torch.nn.Identity(), convert_to_numpy=True,
    ))


def _self_check(model) -> None:
    """Refuse to produce scores from a model that is not computing correctly.

    Finite output is not enough (the fault described in `_model` also produced finite
    garbage), so the float32 scores of a few fixed pairs are compared with the same
    model run in float64, which does not go through the faulty code path, and each
    on-topic passage must outscore its off-topic partner.
    """
    import copy

    got = _predict(model, PROBE_PAIRS)
    assert np.isfinite(got).all(), f"non-finite cross-encoder scores: {got}"
    reference = copy.deepcopy(model)
    reference.model.double()
    want = _predict(reference, PROBE_PAIRS)
    worst = float(np.abs(got - want).max())
    assert worst < FLOAT64_TOLERANCE, (
        f"float32 scores differ from the float64 reference by {worst}: {got} vs {want}"
    )
    for i in range(0, len(PROBE_PAIRS), 2):
        assert got[i] > got[i + 1], f"probe {PROBE_PAIRS[i]} does not outscore its control"


def score_pairs(pairs: list[tuple[str, str]]) -> np.ndarray:
    """Raw relevance logit for each (query, text) pair, float32, in input order."""
    scores = _predict(_model(), pairs).astype(np.float32)
    assert scores.shape == (len(pairs),), scores.shape
    assert np.isfinite(scores).all(), "cross-encoder produced a non-finite score"
    return scores


def hub_revision(name: str) -> str:
    """The Hub commit of `name` that loading it from the local cache resolves to (the
    dense-model scripts load all-mpnet-base-v2 without pinning a revision)."""
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(name, local_files_only=True)).name


def settings() -> dict:
    """What a reader needs to reproduce a set of scores."""
    import sentence_transformers
    import torch
    import transformers

    return {
        "model": RERANK_MODEL,
        "revision": RERANK_REVISION,
        "rerank_candidates": RERANK_CANDIDATES,
        "score": "raw relevance logit (activation_fn=Identity), float32",
        "device": DEVICE,
        "batch_size": BATCH_SIZE,
        "max_length": MAX_LENGTH,
        "sentence_transformers": sentence_transformers.__version__,
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "machine": platform.machine(),
    }


def main() -> None:
    facts, queries = all_strings()
    pairs = [(q, f) for q in queries for f in facts]
    print(f"scoring {len(pairs)} pairs ({len(queries)} queries x {len(facts)} facts) "
          f"with {RERANK_MODEL}@{RERANK_REVISION[:8]}")

    scores = score_pairs(pairs).reshape(len(queries), len(facts))
    again = score_pairs(pairs[: 4 * BATCH_SIZE])
    assert np.array_equal(again, scores.reshape(-1)[: 4 * BATCH_SIZE]), (
        "scoring the same pairs twice gave different values"
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "rerank_scores.npz"
    np.savez_compressed(out, queries=np.array(queries), texts=np.array(facts), scores=scores)

    meta = dict(settings(), n_queries=len(queries), n_texts=len(facts), n_pairs=len(pairs),
                note="scores[i, j] is the score of (queries[i], texts[j])")
    (RESULTS_DIR / "rerank_scores_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {out} ({scores.shape[0]}x{scores.shape[1]})")


if __name__ == "__main__":
    main()
