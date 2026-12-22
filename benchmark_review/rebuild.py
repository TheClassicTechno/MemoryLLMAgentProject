"""Offline verification of input hashes, retrieval and split assignments."""

import argparse, hashlib
from synthetic import *
from reconstruct import stories, cluster

sys.path.insert(0, str(ROOT / "extensions_dec20"))
from transfer import cases

HERE = Path(__file__).parent


def read(p):
    return json.loads(p.read_text())


def fingerprint(folder):
    return [
        hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(Path(folder).glob("*_*.json"))
    ]


def validate(folder, archive, cache=None):
    if fingerprint(folder) != read(HERE / "input_hashes.json"):
        raise ValueError("unexpected persona source files")
    checks = ROOT / "checks_dec21"
    records = read(checks / "downstream.json")
    expected = {(r["dataset"], r["i"], r["method"], r["k"]): r["hit"] for r in records}
    actual = {}
    for name, data, fn, ks in [
        ("persona", list(cases(folder)), "vectors", [50, 100]),
        ("babi", list(stories(archive)), "external", [10]),
    ]:
        v = (
            np.load(cache / (fn + ".npy"), allow_pickle=False)
            if cache
            else embed([dict(question=q, messages=m) for q, m, _, _ in data])
        )
        if name == "persona":
            for key, d in read(checks / "semantic.json").items():
                groups, folds = cluster(data, v, float(key))
                if groups != d["labels"] or (
                    key == "0.95" and folds != read(checks / "folds.json")
                ):
                    raise ValueError("split mismatch")
        for i, ((q, m, e, _), x) in enumerate(zip(data, v, strict=True)):
            scores = np.einsum("ij,j->i", x[1:].astype(float), x[0].astype(float))
            for k in ks:
                for method, ix in select(q, m[-k:], scores[-k:]).items():
                    actual[name, i, method, k] = int(e in ix + len(m) - k)
    if len(actual) != len(records) or actual != expected:
        raise ValueError("retrieval mismatch")
    print("Verified", len(actual), "retrieval rows and group assignments")
    data = list(generate())
    v = np.load(cache / "syn.npy", allow_pickle=False) if cache else embed(data)
    rows = read(HERE / "synthetic_scores.json")
    for (_, result), stored in zip(jobs(data, v), rows, strict=True):
        if any(stored[k] != value for k, value in result.items()):
            raise ValueError("synthetic mismatch")
    print("Verified", len(rows), "synthetic retrieval rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    validate(args.folder, args.archive, args.cache)
