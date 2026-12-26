"""Write the notes and answers for the relative-date experiment.

Design: design/prespec_longmemeval_dates.md, with Amendment 1. Scoring: longmemeval_dates_score.py.

    python neurips_experiments/longmemeval_dates_run.py hashes             # print prompt hashes, no model
    python neurips_experiments/longmemeval_dates_run.py check --set full   # start-up checks only, no model
    python neurips_experiments/longmemeval_dates_run.py run --set trial    # the 9 excluded questions
    python neurips_experiments/longmemeval_dates_run.py run --set full     # the 118 questions

Run the same command again to resume. Nothing already saved is redone or overwritten. For a second
attempt from scratch, give it another folder with --name.

Notes and answers go to data/longmemeval_dates/<name>/ (ignored by git, because they paraphrase the
dataset). Only protocol.json, with hashes, settings and question IDs, goes to results/.

DECISIONS (section 10 of the pre-spec), all in configs/longmemeval_dates.json. The first value is
the proposed one. A change that alters a prompt also needs new prompt hashes: run `hashes`, check
the change is the one you wanted, and paste the output into the config.

    1  main_population                all | earlier_session
    2  plain_writer_sees_session_date false | true
    3  question_time_resolution       reader | separate_step
    4  date_format                    iso | day_month_year
    5  question_type_changes          {} | {"<question id>": "count" | "order" | "other"}
    6  f0853d11_accepts               as_listed | first_count_and_inclusive (used by `score draft-key`)
    7  answer_key_author, reference_sheet_author, sorters   names or labels, recorded only
    8  where it runs                  any machine whose local Ollama has the model digest in the config
    9  nick_followup.py               copied here; see nick_followup_source in the config

The pre-spec gives no wording for the second options of 2 and 3. The wording in KEEP_RELATIVE and
REWRITER is a suggestion to agree on before choosing them.
"""
import argparse
import csv
import fcntl
import hashlib
import json
import os
import random
import subprocess
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import nick_followup
from nick_followup import MODEL, READER, WRITER

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/longmemeval_dates.json"
DATASET = ROOT / "data/longmemeval/longmemeval_s_cleaned.json"
PRIVATE = ROOT / "data/longmemeval_dates"
PUBLIC = ROOT / "results/longmemeval_dates"
SEED = 42
NOTE_WORDS = 35
VERSIONS = ("never", "note_written", "question_answered")

REAL_DATES = ("Write the calendar date of each event as {day}, worked out from the session date. Use {month} or YYYY "
              "if that is all you can work out. Do not use relative dates such as yesterday or last Friday. If a date "
              "cannot be worked out, leave it out.")
KEEP_RELATIVE = "Keep relative dates such as yesterday or last Friday in the user's own words. Do not work out calendar dates."
REWRITER = ("Rewrite the note so that every relative date, such as yesterday or last Friday, becomes a calendar date "
            "written as {day}. Change nothing else. Output only the note.")
RELATIVE_NOTE = "Relative dates in this note count from this day."
RANDOM_ORDER = "The notes are in random order."

CHOICES = {"main_population": ("all", "earlier_session"), "plain_writer_sees_session_date": (False, True),
           "question_time_resolution": ("reader", "separate_step"), "date_format": ("iso", "day_month_year"),
           "f0853d11_accepts": ("as_listed", "first_count_and_inclusive")}
DATE_NAMES = {"iso": dict(day="YYYY-MM-DD", month="YYYY-MM"), "day_month_year": dict(day="D Month YYYY", month="Month YYYY")}


def stop(message):
    raise SystemExit(f"Refusing to continue: {message}")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_config(path=CONFIG):
    return json.loads(Path(path).read_text())


def check_decisions(decisions):
    for name, allowed in CHOICES.items():
        if name in decisions and decisions[name] not in allowed:
            stop(f"{name} is {decisions[name]!r}, expected one of {allowed}")


# ---------------------------------------------------------------- prompts

def show_date(day, cfg):
    if cfg["decisions"]["date_format"] == "iso":
        return f"{day:%Y-%m-%d} ({day:%A})"
    return f"{day.day} {day:%B %Y} ({day:%A})"


def writer_messages(kind, day, text, cfg):
    """kind 'plain' is used by never and question_answered, 'dated' by note_written."""
    dated_prompt = f"Session date: {show_date(day, cfg)}\n{text}"
    if kind == "dated":
        return WRITER + " " + REAL_DATES.format(**DATE_NAMES[cfg["decisions"]["date_format"]]), dated_prompt
    if cfg["decisions"]["plain_writer_sees_session_date"]:
        return WRITER + " " + KEEP_RELATIVE, dated_prompt
    return WRITER, text


def with_session_date(note, day, cfg):
    return f"(Source conversation session: {show_date(day, cfg)}. {RELATIVE_NOTE}) {note}"


def rewrite_messages(note, day, cfg):
    return REWRITER.format(**DATE_NAMES[cfg["decisions"]["date_format"]]), with_session_date(note, day, cfg)


def note_kind(version, cfg):
    if version == "note_written":
        return "dated"
    if version == "question_answered" and cfg["decisions"]["question_time_resolution"] == "separate_step":
        return "resolved"
    return "plain"


def reader_notes(version, notes, cfg):
    """The notes as the reader sees them. notes: list of (note, session day), already in order."""
    if version == "question_answered" and note_kind(version, cfg) == "plain":
        return [with_session_date(n, d, cfg) for n, d in notes]
    return [n for n, _ in notes]


def reader_prompt(version, notes, question_day, question, cfg):
    lines = "".join(f"- {n}\n" for n in reader_notes(version, notes, cfg))
    return f"{RANDOM_ORDER}\nNotes:\n{lines}Question date: {show_date(question_day, cfg)}\nQuestion: {question}"


def prompt_fingerprints(cfg):
    """Hash each full prompt, built for one made-up example, so wording and layout are both covered."""
    check_decisions(cfg["decisions"])
    first, second, asked = (datetime(2030, 3, d).date() for d in (4, 8, 20))
    notes = [("Made-up note one.", first), ("Made-up note two.", second)]
    built = {f"writer_{k}": writer_messages(k, second, "Made-up user turn.", cfg) for k in ("plain", "dated")}
    built.update({f"reader_{v}": (READER, reader_prompt(v, notes, asked, "Made-up question?", cfg)) for v in VERSIONS})
    if cfg["decisions"]["question_time_resolution"] == "separate_step":
        built["rewriter"] = rewrite_messages("Made-up note one.", first, cfg)
    return {k: hashlib.sha256(json.dumps(v).encode()).hexdigest() for k, v in built.items()}


# ---------------------------------------------------------------- questions

def day_of(stamp):
    return datetime.strptime(stamp[:10], "%Y/%m/%d").date()


def timestamp(stamp):
    return datetime.strptime(stamp, "%Y/%m/%d (%a) %H:%M")


def cases(data, cfg, which):
    """The questions of one set, with the user turns of their support sessions."""
    decisions = cfg["decisions"]
    pool = {x["question_id"]: x for x in data
            if x["question_type"] == "temporal-reasoning" and not x["question_id"].endswith("_abs")}
    excluded = set(cfg["excluded_ids"])
    types = {q: t for t, ids in cfg["question_types"].items() for q in ids}
    unknown = set(decisions["question_type_changes"]) - set(types)
    if unknown or set(decisions["question_type_changes"].values()) - {"count", "order", "other"}:
        stop(f"question_type_changes has an unknown question or type: {decisions['question_type_changes']}")
    types.update(decisions["question_type_changes"])
    if not excluded <= set(pool) or set(types) != set(pool) - excluded:
        wrong = sorted((excluded - set(pool)) | (set(types) ^ (set(pool) - excluded)))
        stop(f"the question lists in the config do not match the dataset: {wrong}")

    built, turns = {}, {}
    for q, x in pool.items():
        sessions, turns[q] = [], set()
        later_support = False
        for sid in x["answer_session_ids"]:
            i = x["haystack_session_ids"].index(sid)
            later_support |= timestamp(x["haystack_dates"][i]) > timestamp(x["question_date"])
            said = [t["content"] for t in x["haystack_sessions"][i] if t["role"] == "user"]
            turns[q].update(said)
            sessions.append(dict(sid=sid, day=day_of(x["haystack_dates"][i]), text="\n".join(said)))
        asked = day_of(x["question_date"])
        built[q] = dict(id=q, type=types.get(q), question=x["question"], reference=str(x["answer"]), asked=asked,
                        sessions=sessions, same_day=all(s["day"] == asked for s in sessions),
                        overlaps_excluded=False, later_support=later_support)
    chosen = [q for q in pool if (q in excluded) == (which == "trial")]
    seen = {}
    for q in chosen:
        for s in built[q]["sessions"]:
            if seen.setdefault(s["sid"], s) != s:
                stop(f"session {s['sid']} has different text or dates in two questions")
    # Questions that share any user turn are one group.
    group = {q: q for q in chosen}
    for i, q in enumerate(chosen):
        for r in chosen[:i]:
            if turns[q] & turns[r]:
                old, new = group[q], group[r]
                group = {k: new if g == old else g for k, g in group.items()}
    for q in chosen:
        built[q]["group"] = group[q]
        built[q]["overlaps_excluded"] = which != "trial" and any(turns[q] & turns[e] for e in excluded)
    return [built[q] for q in chosen]


def note_order(question_id, sessions):
    """One shuffle per question, the same in every version."""
    sessions = list(sessions)
    random.Random(f"{SEED}:{question_id}").shuffle(sessions)
    return sessions


# ---------------------------------------------------------------- saving

class Rows:
    """An append-only JSONL file with one row per key."""

    def __init__(self, path, key):
        self.path, self.key, self.saved = path, key, {}
        if not path.exists():
            return
        raw = path.read_bytes()
        end = raw.rfind(b"\n") + 1
        if end < len(raw):  # the last write was interrupted: keep the fragment, redo that call
            with path.with_name(path.name + ".partial").open("ab") as f:
                f.write(raw[end:] + b"\n")
            with path.open("r+b") as f:
                f.truncate(end)
        for line in raw[:end].decode().splitlines():
            row = json.loads(line)
            if self.id(row) in self.saved:
                stop(f"{path} has {self.id(row)} twice")
            self.saved[self.id(row)] = row

    def id(self, row):
        return tuple(row[k] for k in self.key)

    def add(self, row):
        assert self.id(row) not in self.saved
        with self.path.open("a") as f:
            f.write(json.dumps(row) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.saved[self.id(row)] = row


def write_new(path, text):
    """Create a file, or stop if it is already there."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", newline="") as f:
            f.write(text)
    except FileExistsError:
        stop(f"{path} already exists and is never overwritten")


# ---------------------------------------------------------------- checks

def installed_digest(model):
    """The digest Ollama reports for the local model. This lists models and runs none."""
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=10) as response:
            models = json.loads(response.read())["models"]
    except (urllib.error.URLError, TimeoutError) as e:
        stop(f"cannot check the model digest, Ollama is not answering ({e})")
    found = [m["digest"] for m in models if m["name"] == model]
    return found[0].split(":")[-1] if found else None


def key_problems(key, wanted):
    from longmemeval_dates_score import entry_problem
    problems = [f"{q}: not in the answer key" for q in wanted if q not in key]
    problems += [f"{q}: not one of this set's questions" for q in key if q not in wanted]
    for q in wanted:
        if q in key:
            if key[q].get("type") != wanted[q]:
                problems.append(f"{q}: type is {key[q].get('type')!r}, the config says {wanted[q]!r}")
            elif entry_problem(key[q]):
                problems.append(f"{q}: {entry_problem(key[q])}")
    return problems


def sheet_problems(path, wanted):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    done = {r["question_id"] for r in rows if r["event"].strip() and r["correct_date"].strip()}
    blank = {r["question_id"] for r in rows if not (r["event"].strip() and r["correct_date"].strip())}
    return sorted((set(wanted) - done) | blank | (done - set(wanted)))


def prepare(which, cfg, dataset, private, get_digest):
    """Run every start-up check, and return the questions and the protocol to freeze."""
    check_decisions(cfg["decisions"])
    problems = []
    digest = get_digest(MODEL)
    if digest != cfg["model_digest"]:
        problems.append(f"model digest for {MODEL} is {digest or 'missing (not installed)'}, expected {cfg['model_digest']}")
    if sha256(nick_followup.__file__) != cfg["nick_followup_sha256"]:
        problems.append("nick_followup.py is not the copied version")
    prompts = prompt_fingerprints(cfg)
    if prompts != cfg["prompt_sha256"]:
        changed = sorted(k for k in set(prompts) | set(cfg["prompt_sha256"]) if prompts.get(k) != cfg["prompt_sha256"].get(k))
        problems.append(f"prompt hashes differ for {changed}")
    if not dataset.exists():
        problems.append(f"dataset is missing: {dataset}")
    elif sha256(dataset) != cfg["dataset_sha256"]:
        problems.append("dataset hash differs")
    if problems:
        stop("; ".join(problems))

    questions = cases(json.loads(dataset.read_text()), cfg, which)
    protocol = dict(set=which, decisions=cfg["decisions"], model=MODEL, model_digest=digest,
                    dataset_sha256=cfg["dataset_sha256"], nick_followup_sha256=cfg["nick_followup_sha256"],
                    nick_followup_source=cfg["nick_followup_source"], prompt_sha256=prompts, seed=SEED, note_words=NOTE_WORDS,
                    questions=[{k: c[k] for k in ("id", "type", "same_day", "group", "overlaps_excluded", "later_support")} for c in questions])
    if which == "full":
        wanted = {c["id"]: c["type"] for c in questions}
        key, sheet = private / "answer_key.json", private / "reference_sheet.csv"
        if not key.exists():
            stop(f"the answer key is written before the run, and {key} is missing")
        if not sheet.exists():
            stop(f"the reference sheet is written before the run, and {sheet} is missing")
        wrong = key_problems(json.loads(key.read_text()), wanted)
        if wrong:
            stop("the answer key is not finished. " + "; ".join(wrong))
        wrong = sheet_problems(sheet, wanted)
        if wrong:
            stop(f"the reference sheet is not finished for {wrong}")
        protocol.update(answer_key_sha256=sha256(key), reference_sheet_sha256=sha256(sheet))
    return questions, protocol


def freeze(protocol, path, saved_rows):
    """Write the protocol at the first start. Later starts must match it exactly."""
    if not path.exists():
        if saved_rows:
            stop(f"there are saved rows but no protocol at {path}")
        write_new(path, json.dumps(protocol, indent=1) + "\n")
        return
    old, new = json.loads(path.read_text()), json.loads(json.dumps(protocol))
    changed = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
    if changed:
        stop(f"these settings changed since the run started: {changed}. Use --name for a new run")


# ---------------------------------------------------------------- running

def call(generate, system, prompt):
    """Return (text, failure). Only an empty or cut-off output is a failure, and its text is returned too.
    Anything else that goes wrong stops the run."""
    try:
        return generate(system, prompt), None
    except ValueError as e:
        # nick_followup.generate raises ValueError(reply) here. A broken reply is also a ValueError, without the dict.
        if not (e.args and isinstance(e.args[0], dict)):
            raise
        reason = e.args[0].get("done_reason")
        return e.args[0].get("message", {}).get("content"), "empty" if reason == "stop" else str(reason)


def run(which, cfg, generate, dataset=DATASET, private=PRIVATE, public=PUBLIC, get_digest=installed_digest, name=None):
    name = name or which
    if Path(name).name != name or name in (".", ".."):
        stop(f"{name!r} is not a plain folder name")
    questions, protocol = prepare(which, cfg, dataset, private, get_digest)
    folder = private / name
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            stop(f"another run is using {folder}")
        notes = Rows(folder / "notes.jsonl", ("sid", "kind"))
        answers = Rows(folder / "answers.jsonl", ("id", "version"))
        freeze(protocol, public / name / "protocol.json", notes.saved or answers.saved)
        log_start(folder)
        write_notes(questions, cfg, generate, notes)
        write_answers(questions, cfg, generate, notes.saved, answers)
    failed = sum(bool(r["failure"]) for r in answers.saved.values())
    print(f"{name}: {len(notes.saved)} notes and {len(answers.saved)} answers saved, {failed} failed answers")


def log_start(folder):
    """Record when each start happened and with which code. Not part of the protocol."""
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    with (folder / "starts.jsonl").open("a") as f:
        f.write(json.dumps(dict(time=datetime.now(timezone.utc).isoformat(), commit=commit, script=sha256(__file__))) + "\n")


def write_notes(questions, cfg, generate, notes):
    kinds = ["plain", "dated"] + (["resolved"] if note_kind("question_answered", cfg) == "resolved" else [])
    for c in questions:
        for s in c["sessions"]:
            for kind in kinds:
                if (s["sid"], kind) in notes.saved:
                    continue
                if kind == "resolved":
                    plain = notes.saved[s["sid"], "plain"]
                    text, failure = ((None, "note failed") if plain["failure"] else
                                     call(generate, *rewrite_messages(plain["note"], s["day"], cfg)))
                else:
                    text, failure = call(generate, *writer_messages(kind, s["day"], s["text"], cfg))
                words = (text or "").split()
                hit_limit = failure == "length"
                if hit_limit and words and kind != "resolved":  # Amendment 1, point 3
                    failure = None
                # The 35-word limit is on what is stored. The rewrite happens after storage, so it is not cut.
                kept = words if kind == "resolved" else words[:NOTE_WORDS]
                notes.add(dict(sid=s["sid"], kind=kind, note=None if failure else " ".join(kept), raw=text,
                               raw_words=len(words), cut=len(kept) < len(words), hit_limit=hit_limit,
                               failure=failure))


def write_answers(questions, cfg, generate, notes, answers):
    for c in questions:
        ordered = note_order(c["id"], c["sessions"])
        for version in random.Random(f"{SEED}:{c['id']}:calls").sample(VERSIONS, len(VERSIONS)):
            if (c["id"], version) in answers.saved:
                continue
            used = [notes[s["sid"], note_kind(version, cfg)] for s in ordered]
            shown = None
            if any(n["failure"] for n in used):
                text, failure = None, "note failed"
            else:
                pairs = [(n["note"], s["day"]) for n, s in zip(used, ordered)]
                shown = reader_notes(version, pairs, cfg)
                text, failure = call(generate, READER, reader_prompt(version, pairs, c["asked"], c["question"], cfg))
            answers.add(dict(id=c["id"], version=version, session_order=[s["sid"] for s in ordered], notes_shown=shown,
                             question_date=show_date(c["asked"], cfg), answer=None if failure else text,
                             failure=failure))


def main():
    p = argparse.ArgumentParser(description="Relative-date experiment: write notes and answers.")
    p.add_argument("step", choices=("hashes", "check", "run"))
    p.add_argument("--set", choices=("trial", "full"), dest="which")
    p.add_argument("--name", help="folder name, if different from the set")
    a = p.parse_args()
    cfg = load_config()
    if a.step == "hashes":
        print(json.dumps(prompt_fingerprints(cfg), indent=1))
        return
    if not a.which:
        p.error("--set is needed")
    if a.step == "check":
        questions, _ = prepare(a.which, cfg, DATASET, PRIVATE, installed_digest)
        print(f"ready: {len(questions)} questions")
    else:
        run(a.which, cfg, nick_followup.generate, name=a.name)


if __name__ == "__main__":
    main()
