"""Freeze label-only copies of the two human LoCoMo audit sheets (Task 2).

The completed sheets hold dataset text (questions, gold answers, notes) and annotator
initials, so they are never committed. This script writes, for each annotator, a CSV with
only: item, label, borderline, note_ids, note_ids_raw, tag.

Normalization (labels themselves are never changed):
  * label: lower-cased; any comment in brackets after it is dropped. A comment counts as a
    borderline flag only in the form "no (borderline: ...)" (none was used).
  * note_ids: ":" read as ";" and empty entries (trailing ";") dropped; order kept.
    note_ids_raw keeps the sheet's value.
  * tag: short tags chosen by Annotator A for the items they commented on, worded so as to
    hold no dataset text. Annotator B left no comments.

Usage:
  python neurips_experiments/human_audit_freeze.py SHEET_A.csv SHEET_B.csv OUT_DIR
Outputs are opened with mode "x": an existing file is never overwritten.
"""
import csv
import os
import re
import sys

ITEMS = [f"M{i:03d}" for i in range(1, 81)]
FIELDS = ["item", "label", "borderline", "note_ids", "note_ids_raw", "tag"]

# Annotator A's comments, replaced by tags A chose (2026-12-16). No dataset text.
TAGS = {
    "A": {
        "M003": "relationship not stated",
        "M007": "not attributed to speaker",
        "M012": "date answer not in notes",
        "M032": "date in question not in notes",
        "M043": "date in question not in notes",
        "M063": "date answer not in notes",
    },
    "B": {},
}

LABEL_RE = re.compile(r"^\s*(yes|no)\s*(?:\((.*)\))?\s*$", re.IGNORECASE | re.DOTALL)


def normalize_label(raw):
    """Return (label, borderline, has_comment) for a raw sheet label."""
    m = LABEL_RE.match(raw)
    if not m:
        raise ValueError(f"unparseable label: {raw!r}")
    label = m.group(1).lower()
    comment = m.group(2)
    borderline = bool(comment) and comment.strip().lower().startswith("borderline")
    return label, borderline, comment is not None


def normalize_note_ids(raw):
    parts = [p.strip() for p in raw.replace(":", ";").split(";")]
    parts = [p for p in parts if p]
    for p in parts:
        if not p.isdigit():
            raise ValueError(f"bad note id {p!r} in {raw!r}")
    return ";".join(parts)


def freeze_rows(sheet_path, annotator):
    with open(sheet_path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if [r["item"] for r in rows] != ITEMS:
        raise ValueError(f"{sheet_path}: items are not M001..M080 in order")
    tags = TAGS[annotator]
    out = []
    for r in rows:
        label, borderline, has_comment = normalize_label(r["answerable_yes_no"])
        if has_comment and not borderline and r["item"] not in tags:
            raise ValueError(f"{r['item']}: comment with no tag assigned")
        ids = normalize_note_ids(r["note_ids"])
        if label == "yes" and not ids:
            raise ValueError(f"{r['item']}: yes without note_ids")
        if label == "no" and ids:
            raise ValueError(f"{r['item']}: no with note_ids")
        out.append({
            "item": r["item"],
            "label": label,
            "borderline": "true" if borderline else "false",
            "note_ids": ids,
            "note_ids_raw": r["note_ids"],
            "tag": tags.get(r["item"], ""),
        })
    return out


def main(sheet_a, sheet_b, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for annotator, path in (("A", sheet_a), ("B", sheet_b)):
        rows = freeze_rows(path, annotator)
        dest = os.path.join(out_dir, f"labels_annotator_{annotator}.csv")
        with open(dest, "x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        n_yes = sum(r["label"] == "yes" for r in rows)
        print(f"{dest}: {len(rows)} items, {n_yes} yes")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
