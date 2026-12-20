import json, numpy as np
from pathlib import Path


def summarize(rows):
    pos, full, limited, recent = np.array([r[1:] for r in rows]).T
    delta = full - limited
    rng = np.random.default_rng(20261220)
    draws = rng.choice(delta, size=(20000, len(delta))).mean(1)
    return dict(
        n=len(pos),
        full=int(sum(full)),
        bounded=int(sum(limited)),
        recent=int(sum(recent)),
        older=int(sum(pos < 50)),
        older_retrieved=int(sum(full[pos < 50])),
        only_full=int(sum(delta == 1)),
        only_bounded=int(sum(delta == -1)),
        delta_pp=delta.mean() * 100,
        interval_pp=(100 * np.quantile(draws, [0.025, 0.975])).tolist(),
    )


if __name__ == "__main__":
    out = summarize(json.loads(Path("memory_checked.json").read_text()))
    print(out)
    Path("memory_summary.json").write_text(json.dumps(out, indent=2))
