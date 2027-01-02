"""Check private key and reference provenance. Print aggregate diagnostics only."""
import csv
import json
from pathlib import Path
import sys
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "neurips_experiments"))
import longmemeval_dates_run as run
import longmemeval_dates_score as score
from longmemeval_dates_sheet_page import load_questions


def unique(pairs):
    if len(pairs) != len(dict(pairs)):
        raise ValueError("Duplicate JSON key")
    return dict(pairs)


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def audit():
    cfg = run.load_config()
    assert run.sha256(run.DATASET) == cfg["dataset_sha256"]
    data = json.loads(run.DATASET.read_text())
    qs = {q["id"]: q for q in load_questions(data, cfg)}
    wanted = {k: q["type"] for k, q in qs.items()}
    key = json.loads((run.PRIVATE / "answer_key.json").read_text(), object_pairs_hook=unique)
    sheet_path = run.PRIVATE / "reference_sheet.csv"
    assert len(qs) == 118 and not run.key_problems(key, wanted)
    assert not run.sheet_problems(sheet_path, wanted)
    sheet = read(sheet_path)
    log = read(run.PRIVATE / "reference_sheet_sources.csv")
    assert len(log) == len(sheet)
    counts = Counter()
    for k, entry in key.items():
        assert entry["question"] == qs[k]["question"]
        assert str(entry["reference"]) == qs[k]["reference"]
        counts[entry["kind"]] += 1
        decision = score.decide(entry["reference"], entry)
        assert decision is not False
        counts["reference_review"] += decision is None
        for variant in entry["variants"]:
            assert not score.is_unknown(variant) and score.decide(variant, entry) is True
            counts["variants"] += 1
        if entry["kind"] == "count":
            for number, unit in entry["accepts"]:
                assert score.decide(f"{number} {unit}s", entry) is True
                counts["quantities"] += 1
        if entry["kind"] == "pick":
            for option in entry["correct"]:
                assert score.decide(option, entry) is True
            for option in entry["others"]:
                assert score.decide(option, entry) is False
        if entry["kind"] == "list":
            names = [options[0] for options in entry["items"]]
            assert score.decide(", ".join(names), entry) is True
            assert score.decide(", ".join(reversed(names)), entry) is not True
    for row, source in zip(sheet, log):
        q = qs[row["question_id"]]
        assert row["question"] == q["question"] and row["reference_answer"] == q["reference"]
        assert all(row[f] == source[f] for f in ("question_id", "event", "correct_date"))
        session, = [s for s in q["sessions"] if s["sid"] == source["session_id"]]
        index = int(source["message"]) - 1
        assert session["stamp"] == source["session_date"] and 0 <= index < len(session["turns"])
        assert session["turns"][index]["role"] == source["role"] and source["how"].strip()
        counts["linked_rows"] += 1
    return dict(counts)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    print(json.dumps(audit(), indent=2, sort_keys=True))
