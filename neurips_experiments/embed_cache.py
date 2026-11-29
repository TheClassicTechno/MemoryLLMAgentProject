"""Precompute dense sentence embeddings for every string the environment can emit.

The environment draws from closed slot/value vocabularies, so the set of possible
fact and query strings is small and fully enumerable (a few hundred). We encode
all of them once here and cache the vectors, which lets `study.py` use a dense
selection rule with nothing but numpy -- no torch, no model load, and a fully
deterministic result that does not depend on GPU/threading nondeterminism.

This script needs sentence-transformers; `study.py` does not. Run it with an
environment that has it, e.g.

    /Users/julih/Documents/evaluateLDR/.venv/bin/python3 neurips_experiments/embed_cache.py

If the cache file is absent, `study.py` simply skips the dense selection rule.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from study import (
    DISTRACTOR_MARKER,
    SLOT_POOLS,
    UNINFORMATIVE_SLOT,
    VALUE_POOLS,
    RESULTS_DIR,
)

MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"


def all_strings() -> tuple[list[str], list[str]]:
    facts: list[str] = []
    for ftype, slots in SLOT_POOLS.items():
        for slot in slots:
            for value in VALUE_POOLS[ftype]:
                base = f"The {slot} is {value}."
                facts.append(base)
                if ftype == "distractor":
                    facts.append(f"{DISTRACTOR_MARKER} {base}")

    queries = [f"What is the {slot}?" for slots in SLOT_POOLS.values() for slot in slots]
    queries.append(f"What is the {UNINFORMATIVE_SLOT}?")
    return sorted(set(facts)), sorted(set(queries))


def main() -> None:
    from sentence_transformers import SentenceTransformer

    facts, queries = all_strings()
    texts = facts + queries
    print(f"encoding {len(texts)} strings ({len(facts)} facts, {len(queries)} queries)")

    model = SentenceTransformer(MODEL_NAME)
    vecs = model.encode(texts, normalize_embeddings=True, batch_size=64,
                        show_progress_bar=False)
    vecs = np.asarray(vecs, dtype=np.float32)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "embeddings.npz"
    np.savez_compressed(out, texts=np.array(texts, dtype=object), vectors=vecs)

    meta = {
        "model": MODEL_NAME,
        "dim": int(vecs.shape[1]),
        "n_texts": len(texts),
        "normalized": True,
        "note": "vectors are L2-normalized, so cosine similarity is a dot product",
    }
    (RESULTS_DIR / "embeddings_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {out} ({vecs.shape[0]}x{vecs.shape[1]})")


if __name__ == "__main__":
    main()
