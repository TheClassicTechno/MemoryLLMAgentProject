import json, random, hashlib
from pathlib import Path
import numpy as np


def cases(folder):
    people = set()
    for f in sorted(Path(folder).glob("*_*.json")):
        rows = json.loads(f.read_text())["evidence_items"]
        ids = {r["personId"] for r in rows}
        assert len(ids) == 1 and not people & ids
        people.update(ids)
        rand = random.Random(20261220 + len(people))
        rand.shuffle(rows)
        pool = []
        seen = set()
        for r in rows:
            c = r["conversations"][0]["messages"]
            if str(c) in seen:
                continue
            seen.add(str(c))
            if len(r["conversations"]) != 1 or len(r["message_evidences"]) != 1:
                continue
            e = r["message_evidences"][0]["text"]
            if sum(m["text"] == e for m in c) == 1:
                pool.append(r)
        if not pool:
            continue
        target = pool[0]
        e = target["message_evidences"][0]["text"]
        sessions = [r["conversations"][0]["messages"] for r in pool]
        rand.shuffle(sessions)
        msgs = [m["text"] for s in sessions for m in s]
        if msgs.count(e) != 1 or len(msgs) < 100:
            continue
        i = msgs.index(e)
        # Choose a feasible 100-message window containing the marked item.
        start = rand.randint(max(0, i - 99), min(i, len(msgs) - 100))
        yield target["question"], msgs[start : start + 100], i - start, target["answer"]


def hits(scores, i):
    return [
        int(i in (np.argsort(-scores[k:], kind="stable")[:5] + k)) for k in (0, 50)
    ] + [int(i >= 95)]


import re, sys


def words(t):
    return re.findall(r"\w+", str(t).casefold())


def rank(scores, k):
    return (
        np.argsort(-np.asarray(scores)[-k:], kind="stable")[:5] + len(scores) - k
    ).tolist()


def run(folder):
    import torch

    torch.set_num_threads(4)
    from sentence_transformers import SentenceTransformer
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

    model = SentenceTransformer(
        "sentence-transformers/all-mpnet-base-v2", device="cpu", local_files_only=True
    )
    tag = "google/flan-t5-large"
    tok = AutoTokenizer.from_pretrained(tag, local_files_only=True)
    reader = AutoModelForSeq2SeqLM.from_pretrained(tag, local_files_only=True).eval()
    data = list(cases(folder))
    assert len(data) == 86
    original = json.loads((Path(__file__).resolve().parents[1]/"extensions_dec20/memory_checked.json").read_text())
    expected = json.loads((Path(__file__).resolve().parents[1]/"extensions_dec20/transfer.json").read_text())
    rows = []
    for j, (q, msg, i, gold) in enumerate(data):
        x = model.encode(
            [q] + msg, normalize_embeddings=True, batch_size=32, show_progress_bar=False
        )
        dense = np.einsum("ij,j->i", x[1:].astype(float), x[0].astype(float))
        assert np.isfinite(dense).all()
        assert [hashlib.sha256(q.encode()).hexdigest(), i, *hits(dense, i)] == original[
            j
        ]
        a = set(words(q))
        lex = [len(a & b) / len(a | b) for b in map(lambda m: set(words(m)), msg)]
        rec = dict(position=i)
        prompts = []
        for name, s in [("dense", dense), ("lexical", lex)]:
            for k in [25, 50, 75, 100]:
                idx = rank(s, k)
                rec[name + str(k)] = int(i in idx)
                if name == "dense" and k in [50, 100]:
                    prompts.append(
                        "Answer the question using the messages. Question: "
                        + q
                        + " Messages: "
                        + " ".join(msg[l] for l in idx)
                    )
        assert words(gold)
        batch = tok(prompts, return_tensors="pt", padding=True)
        rec["tokens"] = int(batch.input_ids.shape[1])
        with torch.inference_mode():
            y = reader.generate(
                **batch, max_new_tokens=32, num_beams=1, do_sample=False
            )
        for k, t in zip([50, 100], tok.batch_decode(y, skip_special_tokens=True)):
            rec["exact" + str(k)] = int(words(t) == words(gold))
        assert rec == expected[j], (j,rec,expected[j])
        answers = tok.batch_decode(y, skip_special_tokens=True)
        rows.append(dict(i=j,question=q,gold=gold,answer50=answers[0],answer100=answers[1]))
        print(j + 1, flush=True)
    with Path("replayed.jsonl").open("x") as f:
        for row in rows:
            print(json.dumps(row),file=f)


if __name__ == "__main__":
    run(sys.argv[1])
