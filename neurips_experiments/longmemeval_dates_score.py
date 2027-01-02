"""Score the relative-date experiment and sort its errors.

Design: design/prespec_longmemeval_dates.md, sections 4, 6 and 7, with Amendment 1. No step here calls a model.

Before the run (people finish both files by hand):
    python neurips_experiments/longmemeval_dates_score.py draft-key     # data/longmemeval_dates/answer_key.json
    python neurips_experiments/longmemeval_dates_score.py draft-sheet   # data/longmemeval_dates/reference_sheet.csv
After `longmemeval_dates_run.py run --set full` has finished:
    ... review        # answers the code can't decide -> review.csv; fill in right_yes_no
    ... score         # results/longmemeval_dates/full/scores.json and per_question.jsonl
    ... sort-sheets   # one error sheet per sorter; fill in group with 1a, 1b, 2, 3 or B
    ... agreement     # agreement.json, and errors_settled.csv for the differences
    ... errors        # errors.json, including prediction 3

Everything with dataset text stays in data/ (ignored by git). Files in results/ hold only question
IDs, labels and numbers. No step overwrites a file. Decisions are read from the frozen protocol,
not from the config, so editing the config after a run can't change how that run is scored.

Answer key: one entry per question, with `kind` set to
    count  accepts: [[number, unit], ...]             e.g. [[21, "day"], [22, "day"]]
    pick   correct: [names of the right option], others: [names of the wrong options]
    list   items: [[names of the first item], [names of the second item], ...] in the right order
    text   variants: [accepted answers]
Any kind can also list `variants`: whole answers that are right as they stand.
"""
import argparse
import csv
import hashlib
import io
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np

import longmemeval_dates_run as R
from nick_followup import norm

BOOTSTRAPS = 10_000
COMPARISONS = (("note_written", "question_answered"), ("note_written", "never"), ("question_answered", "never"))
SORTED_VERSIONS = ("note_written", "question_answered")
GROUPS = {"1a": "missing", "1b": "missing", "2": "wrong_date", "3": "good_note", "B": "benchmark"}
SHEET_FIELDS = ["question_id", "question", "reference_answer", "event", "correct_date"]
REVIEW_FIELDS = ["item", "question", "reference_answer", "answer", "right_yes_no"]
ERROR_FIELDS = ["item", "question", "reference_answer", "events_and_dates", "notes", "question_date", "group", "comment"]


# ---------------------------------------------------------------- reading an answer

ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
MONTH = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
DATES = re.compile(rf"\b\d{{4}}-\d\d(?:-\d\d)?\b|\b\d{{1,2}}/\d{{1,2}}(?:/\d{{2,4}})?\b"
                   rf"|\b\d{{1,2}}(?:st|nd|rd|th)?(?: of)? {MONTH}\b\.?(?:,? \d{{4}})?"
                   rf"|\b{MONTH}\.? \d{{1,2}}(?:st|nd|rd|th)?\b(?:,? \d{{4}})?|\b{MONTH} \d{{4}}\b|\b(?:19|20)\d\d\b")
QUANTITY = re.compile(r"(\d+(?:\.\d+)?)(?:[\s-]*(day|week|month|year|hour|minute|night)s?\b)?")
HEDGE = re.compile(r"\b(?:not|no|never|more|less|over|under|least|most|between|nearly|almost|half|quarter|unknown|unclear)\b|n't\b")


# A reply that may be saying it doesn't know (Amendment 4, point 1).
UNSURE = re.compile(r"\b(?:unknown|unclear|unsure|uncertain|unable|cannot|can ?not|insufficient|without|no|none|nothing|ambiguous|lack(?:s|ing)?|hard to tell|impossible to tell|undetermined|indeterminate|inconclusive|unavailable|missing|undecidable|perhaps|maybe)\b|n[’']t\b")


def digits(text):
    """Lower-case the text and turn number words into digits, including 'a week' into '1 week'."""
    text = re.sub(r"\b(\d+)[ -]1/2\b(?!/)", r"\1.5", str(text).lower())  # not a date (Amendment 4, point 2)
    for i, ten in enumerate(TENS):
        for j, one in enumerate(ONES[1:10], 1):
            text = re.sub(rf"\b{ten}[ -]{one}\b", str(20 + 10 * i + j), text)
        text = re.sub(rf"\b{ten}\b", str(20 + 10 * i), text)
    for i, one in enumerate(ONES):
        text = re.sub(rf"\b{one}\b", str(i), text)
    return re.sub(r"\ban? (?=(?:day|week|month|year)\b)", "1 ", text)


def amount(number, unit):
    """Weeks become days, the only conversion the pre-spec allows."""
    return (number * 7, "day") if unit == "week" else (number, unit)


def is_unknown(answer):
    return norm(answer) in ("unknown", "the answer is unknown")


def decide(answer, entry):
    """True, False, or None when a person has to decide."""
    # Check signs and uncertainty before normalization can erase them (Amendment 6).
    if entry["kind"] == "count" and not is_unknown(answer):
        raw = " ".join(str(answer).lower().split())
        if (UNSURE.search(raw) or re.search(r"\b(?:minus|negative|not sure)\b", raw)
                or re.search(r"(?<!\w)[−-]\s*\d|[¼½¾⅐-⅞]", digits(raw))):
            return None
    if norm(answer) in {norm(v) for v in entry.get("variants", [])}:
        return True
    if is_unknown(answer):
        return False
    if re.search(r"\b(?:or|either)\b", str(answer).lower()):  # may be two answers (Amendment 1, point 4)
        return None
    return {"count": decide_count, "pick": decide_pick, "list": decide_list, "text": lambda a, e: None}[entry["kind"]](answer, entry)


def decide_count(answer, entry):
    text = digits(answer)
    # Other fractions can disappear as dates, leaving a false integer match.
    if re.search(r"\d[\s-]+(?:and\s+)?\d+\s*/\s*\d+", text):
        return None
    text = DATES.sub(" ", text)
    found = {(float(n), unit or None) for n, unit in QUANTITY.findall(text)}
    if HEDGE.search(text) or len({amount(*f) for f in found}) != 1:
        return None
    number, unit = found.pop()
    if unit is None:
        if not re.fullmatch(r"\s*\d+(?:\.\d+)?[.!]?\s*", text):
            return None
        return any(number == n for n, _ in entry["accepts"])
    return amount(number, unit) in {amount(float(n), u) for n, u in entry["accepts"]}


def find_names(answer, options):
    """Where each option is named. Longer names are matched first so 'electric zither' isn't read as 'zither'."""
    text, found = f" {norm(answer)} ", []
    for name, option in sorted(((norm(n), o) for o, names in options.items() for n in names), key=lambda x: -len(x[0])):
        while f" {name} " in text:
            at = text.index(f" {name} ") + 1
            found.append((at, option))
            text = text[:at] + "#" * len(name) + text[at + len(name):]
    return [o for _, o in sorted(found)]


def decide_pick(answer, entry):
    bare = lambda x: re.sub(r"^(?:the|an?) ", "", norm(x))  # noqa: E731
    if bare(answer) in {bare(n) for n in entry["others"]}:
        return False
    # A longer reply that names only a wrong option may give the right one in other words (Amendment 2, point 1).
    named = set(find_names(answer, {"right": entry["correct"], "wrong": entry["others"]}))
    if named != {"right"} or UNSURE.search(str(answer).lower()) or re.search(r"\b(?:not|neither|never)\b", str(answer).lower()):
        return None
    return True


def decide_list(answer, entry):
    named = find_names(answer, dict(enumerate(entry["items"])))
    turned = re.search(r"\b(?:after|preceded|before|not|earlier|later)\b|n't\b", str(answer).lower())
    if turned or UNSURE.search(str(answer).lower()) or sorted(named) != list(range(len(entry["items"]))):
        return None
    return named == sorted(named)


# ---------------------------------------------------------------- answer key and reference sheet

def entry_problem(entry):
    """What still has to be filled in, or None."""
    kind, names = entry.get("kind"), lambda x: isinstance(x, list) and x and all(isinstance(n, str) and norm(n) for n in x)
    allowed = {"count": ("count",), "order": ("pick", "list", "text"), "other": ("text", "pick", "list", "count")}
    if kind not in allowed.get(entry.get("type"), ()):
        return f"kind {kind!r} does not fit type {entry.get('type')!r}"
    if kind == "count" and not (entry.get("accepts") and all(
            isinstance(n, (int, float)) and u in ("day", "week", "month", "year") for n, u in entry["accepts"])):
        return "accepts needs [number, unit] pairs"
    if kind == "pick" and not (names(entry.get("correct")) and names(entry.get("others"))):
        return "correct and others both need names"
    if kind == "list" and not (len(entry.get("items") or []) > 1 and all(names(i) for i in entry["items"])):
        return "items needs the names in order"
    if kind == "text" and not names(entry.get("variants")):
        return "variants is empty"
    return None


def draft_entry(case, decisions):
    """Fill in what follows directly from the reference answer. The rest is left empty for a person."""
    entry = dict(question=case["question"], reference=str(case["reference"]), type=case["type"], variants=[])
    if case["type"] == "other":
        return dict(entry, kind="text", variants=[entry["reference"]])
    if case["type"] == "order":
        if re.search(r"\border\b|\bsecond\b", case["question"].lower()):
            return dict(entry, kind="list", items=[])
        return dict(entry, kind="pick", correct=[entry["reference"]], others=[])
    text = digits(entry["reference"]).strip()
    unit = r"(day|week|month|year)s?"
    both = re.fullmatch(rf"(\d+) {unit}(?: ago)?\. (\d+) {unit} \(including the last day\) is also acceptable\.", text)
    one = re.fullmatch(rf"(\d+(?:\.\d+)?)(?: {unit})?(?: ago)?\.?", text)
    accepts = []
    if both:
        first, second = int(both[1]), int(both[3])
        if case["id"] == "f0853d11" and decisions["f0853d11_accepts"] == "first_count_and_inclusive":
            second = first + 1
        accepts = [[first, both[2]], [second, both[4]]]
    elif one:
        asked = re.search(r"how many (day|week|month|year)s?\b", case["question"].lower())
        named = one[2] or (asked and asked[1])
        if named:
            accepts = [[float(one[1]) if "." in one[1] else int(one[1]), named]]
    return dict(entry, kind="count", accepts=accepts)


def full_questions(dataset=R.DATASET):
    cfg = R.load_config()
    R.check_decisions(cfg["decisions"])
    if R.sha256(dataset) != cfg["dataset_sha256"]:
        R.stop("dataset hash differs")
    return R.cases(json.loads(dataset.read_text()), cfg, "full"), cfg


def draft_key(private=R.PRIVATE):
    questions, cfg = full_questions()
    key = {c["id"]: draft_entry(c, cfg["decisions"]) for c in questions}
    R.write_new(private / "answer_key.json", json.dumps(key, indent=1, ensure_ascii=False) + "\n")
    todo = [q for q in key if entry_problem(key[q])]
    print(f"{len(key)} entries drafted. {len(todo)} need filling in, and all need checking: {' '.join(todo)}")


def draft_sheet(private=R.PRIVATE):
    questions, _ = full_questions()
    rows = [dict(question_id=c["id"], question=c["question"], reference_answer=c["reference"]) for c in questions]
    R.write_new(private / "reference_sheet.csv", as_csv(SHEET_FIELDS, rows))
    print("Fill in one row per event the question needs, copying the row if there are several. "
          "Write 'none' as the date if the question needs no date.")


# ---------------------------------------------------------------- a finished run

def as_csv(fields, rows):
    out = io.StringIO()
    w = csv.DictWriter(out, fields)
    w.writeheader()
    w.writerows(rows)
    return out.getvalue()


def read_csv(path):
    if not path.exists():
        R.stop(f"{path} is missing")
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def load_run(private, public, name):
    """The frozen protocol, answer key, notes and answers of a finished full run."""
    protocol_path = public / name / "protocol.json"
    if not protocol_path.exists():
        R.stop(f"no protocol at {protocol_path}")
    protocol = json.loads(protocol_path.read_text())
    if protocol["set"] != "full":
        R.stop("only the full set is scored")
    if R.sha256(private / "answer_key.json") != protocol["answer_key_sha256"]:
        R.stop("the answer key changed after the run started")
    if R.sha256(private / "reference_sheet.csv") != protocol["reference_sheet_sha256"]:
        R.stop("the reference sheet changed after the run started")
    key = json.loads((private / "answer_key.json").read_text())
    notes = R.Rows(private / name / "notes.jsonl", ("sid", "kind")).saved
    answers = R.Rows(private / name / "answers.jsonl", ("id", "version")).saved
    if set(answers) != {(q["id"], v) for q in protocol["questions"] for v in R.VERSIONS}:
        R.stop("the run is not finished")
    return protocol, key, notes, answers


def item_id(question_id, answer):
    return hashlib.sha256(json.dumps([question_id, answer]).encode()).hexdigest()[:10]


def undecided(key, answers):
    """Answers the code can't decide, once each even if several versions gave the same one."""
    items = {}
    for (q, _), r in answers.items():
        if not r["failure"] and decide(r["answer"], key[q]) is None:
            items[item_id(q, r["answer"])] = (q, r["answer"])
    return items


def review(private=R.PRIVATE, public=R.PUBLIC, name="full"):
    _, key, _, answers = load_run(private, public, name)
    items = undecided(key, answers)
    rows = [dict(item=i, question=key[items[i][0]]["question"], reference_answer=key[items[i][0]]["reference"],
                 answer=items[i][1]) for i in sorted(items)]  # sorted by hash, so the order says nothing
    path = private / name / "review.csv"
    R.write_new(path, as_csv(REVIEW_FIELDS, rows))
    print(f"{len(rows)} answers to decide in {path}. Section 4 still applies: two different answers is wrong")


def judge(key, answers, review_path):
    """(right, how it was decided) for every question and version."""
    items, labels = undecided(key, answers), {}
    if items:
        if not review_path.exists():
            R.stop(f"{len(items)} answers need a person. Run the review step first")
        labels = {r["item"]: r["right_yes_no"].strip().lower() for r in read_csv(review_path)}
        if set(labels) != set(items) or set(labels.values()) - {"yes", "no"}:
            R.stop(f"the review in {review_path} is not finished: right_yes_no must be yes or no on every row")
    out = {}
    for (q, v), r in answers.items():
        if r["failure"]:
            out[q, v] = (0, "failed call")
            continue
        verdict = decide(r["answer"], key[q])
        out[q, v] = (int(verdict), "code") if verdict is not None else (int(labels[item_id(q, r["answer"])] == "yes"), "person")
    return out


# ---------------------------------------------------------------- statistics

def resampled_means(values, subsets, group):
    """The mean of each subset in each bootstrap resample of whole groups, always with the same seed."""
    names = {g: i for i, g in enumerate(sorted({group[q] for ids in subsets for q in ids}, key=str))}
    pick = np.random.default_rng(R.SEED).integers(0, len(names), (BOOTSTRAPS, len(names)))
    means = []
    for ids in subsets:
        total, size = np.zeros(len(names)), np.zeros(len(names))
        for q in ids:
            total[names[group[q]]] += values[q]
            size[names[group[q]]] += 1
        drawn = size[pick].sum(1)
        means.append(np.divide(total[pick].sum(1), drawn, out=np.full(BOOTSTRAPS, np.nan), where=drawn > 0))
    return means


def interval(samples):
    # A resample can miss a tiny subset completely. It then has no mean and is left out.
    return [round(float(x), 2) for x in np.nanpercentile(100 * samples, [2.5, 97.5])]


def compare(first, second, ids, group):
    """Paired comparison in percentage points, with a 95% interval."""
    if not ids:
        return None
    gain = {q: first[q] - second[q] for q in ids}
    net = sum(gain.values())
    return dict(n=len(ids), first_right=sum(first[q] for q in ids), second_right=sum(second[q] for q in ids),
                only_first=sum(g > 0 for g in gain.values()), only_second=sum(g < 0 for g in gain.values()),
                net=net, points=round(100 * net / len(ids), 2), interval=interval(*resampled_means(gain, [ids], group)))


def count_minus_order(right, ids, types, group):
    """How much more note_written gains over never on counting than on order, in points."""
    gain = {q: right["note_written"][q] - right["never"][q] for q in ids}
    count, order = ([q for q in ids if types[q] == t] for t in ("count", "order"))
    if not count or not order:
        return None
    mean = lambda qs: 100 * sum(gain[q] for q in qs) / len(qs)  # noqa: E731
    count_means, order_means = resampled_means(gain, [count, order], group)
    return dict(counting=round(mean(count), 2), order=round(mean(order), 2), points=round(mean(count) - mean(order), 2),
                interval=interval(count_means - order_means))


def predictions(right, ids, types, group):
    """Predictions 1, 2 and 4, always on all the questions, since they were written about all 118."""
    one = compare(right["note_written"], right["question_answered"], ids, group)
    two = compare(right["note_written"], right["never"], ids, group)
    four = count_minus_order(right, ids, types, group)
    for p in (one, two, four):
        if p:
            p["interval_excludes_zero"] = p["interval"][0] > 0 or p["interval"][1] < 0
    one["held"] = 100 * one["net"] > 5 * one["n"]
    two["held"] = 12 <= two["net"] <= 35
    if four:
        four["held"] = four["counting"] > four["order"]
    return {"1": one, "2": two, "4": four}


def prediction_3(groups):
    return groups["missing"] > max(groups["wrong_date"], groups["good_note"])


def note_lengths(notes):
    out = {}
    for kind in sorted({k for _, k in notes}):
        rows = [n for (_, k), n in notes.items() if k == kind and not n["failure"]]
        out[kind] = dict(notes=len(rows), failed=sum(k == kind and bool(n["failure"]) for (_, k), n in notes.items()),
                         mean_words=round(float(np.mean([len(n["note"].split()) for n in rows])), 1) if rows else None,
                         mean_words_before_cut=round(float(np.mean([n["raw_words"] for n in rows])), 1) if rows else None,
                         cut=sum(n["cut"] for n in rows),
                         hit_limit=sum(n["hit_limit"] for (_, k), n in notes.items() if k == kind))
    return out


def score(private=R.PRIVATE, public=R.PUBLIC, name="full"):
    out, rows_path = public / name / "scores.json", public / name / "per_question.jsonl"
    for p in (out, rows_path):
        if p.exists():
            R.stop(f"{p} already exists and is never overwritten")
    protocol, key, notes, answers = load_run(private, public, name)
    judged = judge(key, answers, private / name / "review.csv")
    info = {q["id"]: q for q in protocol["questions"]}
    ids, group, types = list(info), {q: i["group"] for q, i in info.items()}, {q: i["type"] for q, i in info.items()}
    right = {v: {q: judged[q, v][0] for q in ids} for v in R.VERSIONS}
    subsets = {"all": ids, "earlier_session": [q for q in ids if not info[q]["same_day"]],
               "same_day": [q for q in ids if info[q]["same_day"]],
               "no_later_support": [q for q in ids if not info[q]["later_support"]],
               "without_f0853d11": [q for q in ids if q != "f0853d11"],
               "without_overlap": [q for q in ids if not info[q]["overlaps_excluded"]]}
    subsets.update({t: [q for q in ids if types[q] == t] for t in ("count", "order", "other")})
    how = lambda v, h: sum(judged[q, v][1] == h for q in ids)  # noqa: E731
    result = dict(
        main_population=protocol["decisions"]["main_population"], questions=len(ids), groups=len(set(group.values())),
        right={v: sum(right[v].values()) for v in R.VERSIONS},
        percent_right={s: {v: round(100 * sum(right[v][q] for q in qs) / len(qs), 2) for v in R.VERSIONS}
                       for s, qs in subsets.items() if qs},
        decided_by_hand={v: how(v, "person") for v in R.VERSIONS}, failures={v: how(v, "failed call") for v in R.VERSIONS},
        comparisons={s: {f"{a} minus {b}": compare(right[a], right[b], qs, group) for a, b in COMPARISONS}
                     for s, qs in subsets.items()},
        predictions=predictions(right, ids, types, group),
        counting_minus_order={s: count_minus_order(right, subsets[s], types, group) for s in ("earlier_session", "same_day")},
        notes=note_lengths(notes),
        raw_sha256={f: R.sha256(private / name / f) for f in ("notes.jsonl", "answers.jsonl")})
    R.write_new(rows_path, "".join(json.dumps(dict(id=q, version=v, right=judged[q, v][0], decided_by=judged[q, v][1])) + "\n"
                                   for q in ids for v in R.VERSIONS))
    R.write_new(out, json.dumps(result, indent=1) + "\n")
    return result


# ---------------------------------------------------------------- sorting errors

def sort_sheets(private=R.PRIVATE, public=R.PUBLIC, name="full"):
    protocol, key, _, answers = load_run(private, public, name)
    path = public / name / "per_question.jsonl"
    if not path.exists():
        R.stop("score the run first")
    wrong = [(r["id"], r["version"]) for r in map(json.loads, path.read_text().splitlines())
             if r["version"] in SORTED_VERSIONS and not r["right"] and r["decided_by"] != "failed call"]
    random.Random(R.SEED).shuffle(wrong)
    events = {}
    for r in read_csv(private / "reference_sheet.csv"):
        events.setdefault(r["question_id"], []).append(f"{r['event']}: {r['correct_date']}")
    rows, sort_key = [], {}
    for i, (q, v) in enumerate(wrong, 1):
        item = f"E{i:03}"
        sort_key[item] = [q, v]
        rows.append(dict(item=item, question=key[q]["question"], reference_answer=key[q]["reference"],
                         events_and_dates="\n".join(events[q]), question_date=answers[q, v]["question_date"],
                         notes="\n".join("- " + n for n in answers[q, v]["notes_shown"])))
    R.write_new(private / name / "sort_key.json", json.dumps(sort_key, indent=1) + "\n")
    for sorter in protocol["decisions"]["sorters"]:
        R.write_new(private / name / f"errors_{sorter}.csv", as_csv(ERROR_FIELDS, rows))
    print(f"{len(rows)} errors to sort, one sheet each for {protocol['decisions']['sorters']}")


def read_groups(path, items):
    groups = {r["item"]: r["group"].strip() for r in read_csv(path)}
    bad = sorted(i for i in set(items) | set(groups) if groups.get(i) not in GROUPS or i not in items)
    if bad:
        R.stop(f"{path.name}: group must be one of {list(GROUPS)} on every row, check {bad}")
    return groups


def agreement(private=R.PRIVATE, public=R.PUBLIC, name="full"):
    protocol, _, _, _ = load_run(private, public, name)
    items = json.loads((private / name / "sort_key.json").read_text())
    sorters = protocol["decisions"]["sorters"]
    sheets = [private / name / f"errors_{s}.csv" for s in sorters]
    one, two = (read_groups(p, items) for p in sheets)
    pairs = [(GROUPS[one[i]], GROUPS[two[i]]) for i in items]
    same = sum(a == b for a, b in pairs)
    left, right = (Counter(p[k] for p in pairs) for k in (0, 1))
    chance = sum(left[g] * right[g] for g in left) / len(pairs) ** 2 if pairs else 0
    kappa = round((same / len(pairs) - chance) / (1 - chance), 3) if pairs and chance < 1 else None
    result = dict(items=len(pairs), same_group=same, percent=round(100 * same / len(pairs), 1) if pairs else None, kappa=kappa)
    R.write_new(public / name / "agreement.json", json.dumps(result, indent=1) + "\n")
    settled = [dict(r, group=one[r["item"]] if one[r["item"]] == two[r["item"]] else "",
                    comment=f"{one[r['item']]} / {two[r['item']]}") for r in read_csv(sheets[0])]
    R.write_new(private / name / "errors_settled.csv", as_csv(ERROR_FIELDS, settled))
    return result


def errors(private=R.PRIVATE, public=R.PUBLIC, name="full"):
    load_run(private, public, name)
    if not (public / name / "agreement.json").exists():
        R.stop("report agreement before settling differences")
    items = json.loads((private / name / "sort_key.json").read_text())
    settled = read_groups(private / name / "errors_settled.csv", items)
    scored = [json.loads(x) for x in (public / name / "per_question.jsonl").read_text().splitlines()]
    labels = {v: Counter(settled[i] for i, (_, w) in items.items() if w == v) for v in SORTED_VERSIONS}
    groups = {v: {g: sum(n for label, n in c.items() if GROUPS[label] == g) for g in ("missing", "wrong_date", "good_note", "benchmark")}
              for v, c in labels.items()}
    result = dict(groups=groups, missing_split={v: dict(event_missing=c["1a"], date_missing=c["1b"]) for v, c in labels.items()},
                  failed_calls={v: [r["id"] for r in scored if r["version"] == v and r["decided_by"] == "failed call"]
                                for v in SORTED_VERSIONS},
                  prediction_3_held=prediction_3(groups["note_written"]))
    R.write_new(public / name / "errors.json", json.dumps(result, indent=1) + "\n")
    return result


def main():
    steps = {"draft-key": draft_key, "draft-sheet": draft_sheet, "review": review, "score": score,
             "sort-sheets": sort_sheets, "agreement": agreement, "errors": errors}
    p = argparse.ArgumentParser(description="Relative-date experiment: answer key, scoring and error sorting.")
    p.add_argument("step", choices=steps)
    p.add_argument("--name", default="full", help="run folder")
    a = p.parse_args()
    result = steps[a.step]() if a.step.startswith("draft") else steps[a.step](name=a.name)
    if result:
        print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
