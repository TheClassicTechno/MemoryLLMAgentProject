"""Interaction on recall in percentage points."""

import json
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1] / "results/naacl"


def contrast(c):
    return (c["full_dense"] - c["bounded_dense"]) - (
        c["full_recency"] - c["bounded_recency"]
    )


def clustered(rows):
    if len({r["cid"] for r in rows}) != len(rows) or len(rows) < 2:
        raise ValueError("Duplicate or missing clusters")
    n = np.array([r["n_questions"] for r in rows])
    effects = np.array([r["access"] for r in rows]) * 100
    if min(n) <= 0 or not np.isfinite(effects).all():
        raise ValueError("Invalid conversation")

    def pooled(idx):
        return (n * effects)[idx].sum(axis=-1) / n[idx].sum(axis=-1)

    idx = np.arange(len(n))
    rng = np.random.default_rng(20261219)
    draws = pooled(rng.choice(idx, (20000, len(n))))
    return dict(
        questions=int(n.sum()),
        conversations=len(n),
        pooled_pp=float(pooled(idx)),
        equal_conversation_pp=float(effects.mean()),
        interval_pp=np.quantile(draws, [0.025, 0.975]).tolist(),
        omit_one_pp={
            str(r["cid"]): float(pooled(idx[idx != i])) for i, r in enumerate(rows)
        },
    )


def factorial(path, synthetic):
    from collections import defaultdict

    groups = defaultdict(dict)
    fields = ["keep_all+dense", "recency+dense", "keep_all+recency", "recency+recency"]
    with path.open() as f:
        for line in f:
            r = json.loads(line)
            if synthetic and not r["informative"]:
                continue
            key = (
                r["retention" if synthetic else "retention_rule"] + "+" + r["selection"]
            )
            if key not in fields:
                continue
            q = (r["episode_id"], r["question_id"]) if synthetic else (r["qid"], 0)
            cell = groups[r["k_memory" if synthetic else "K"], q]
            val = r["recalled" if synthetic else "rec_all"]
            if key in cell or val not in (0, 1):
                raise ValueError("Duplicate or nonbinary outcome")
            cell[key] = val
    output = {}
    qs = sorted({q for k, q in groups})
    frozen = json.loads((R / "longmemeval_by_type.json").read_text())["by_K"]
    for k in sorted({k for k, q in groups}):
        a = np.array([[groups[k, q][f] for f in fields] for q in qs])
        if not synthetic:
            np.testing.assert_allclose(
                a.mean(0), [frozen[str(k)]["all"]["recall"][f] for f in fields]
            )
        diff = a @ np.array([1, -1, -1, 1])
        per = defaultdict(list)
        for (unit, _), d in zip(qs, diff):
            per[unit].append(d)
        clusters = np.array(list(per.values()))
        if clusters.shape != ((300, 2) if synthetic else (470, 1)):
            raise ValueError("Wrong unit counts")
        vals = clusters.mean(1) * 100
        rng = np.random.default_rng(20261219)
        boot = np.concatenate(
            [rng.choice(vals, (1000, len(vals))).mean(1) for i in range(20)]
        )
        output[str(k)] = dict(
            n=len(qs),
            units=len(vals),
            interaction_pp=vals.mean(),
            interval_pp=np.quantile(boot, [0.025, 0.975]).tolist(),
        )
    return output


def run():
    table = json.loads((R / "decomposition_orders.json").read_text())
    values = {}
    for key, row in table.items():
        if isinstance(row, dict):
            values[key] = contrast(row["cells"])
            np.testing.assert_allclose(values[key], row["interaction"], atol=1e-10)
    # FIFO at K>=5 retains the same five most recent turns selected from full history.
    data = json.loads((R / "locomo_per_conversation.json").read_text())
    if (
        data["config"]["K"] != 50
        or data["config"]["k_retrieval"] != 5
        or table["locomo_K50"]["order2_access"] != 0
    ):
        raise ValueError("Recency identity requires verification")
    out = clustered(data["per_conversation"])
    np.testing.assert_allclose(
        [out["questions"], out["conversations"], out["pooled_pp"]],
        [1122, 10, values["locomo_K50"]],
        rtol=1e-10,
    )
    synth = factorial(R.parent / "neurips/per_question_records.jsonl", True)
    lme = factorial(R.parent / "extensions/longmemeval_stream_records.jsonl", False)
    np.testing.assert_allclose(
        synth["5"]["interaction_pp"], values["synthetic_informative"]
    )
    return dict(interaction_pp=values, locomo_K50=out, synthetic=synth, longmemeval=lme)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
