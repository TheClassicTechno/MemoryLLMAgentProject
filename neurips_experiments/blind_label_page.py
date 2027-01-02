"""A local page for labeling a blinded review sheet by hand. No step here calls a model or suggests a label.

    .venv/bin/python neurips_experiments/blind_label_page.py convomem
    .venv/bin/python neurips_experiments/blind_label_page.py task4

Reads data/julia_dec25/blind_review/<sheet>.csv, which is never changed, and saves every label as you go to
<sheet>_completed.csv next to it, with the same items, order and text. Stop with Ctrl-C and run it again to
carry on. The page is only reachable from this computer, and data/ is ignored by git.
"""
import argparse
import csv
import io
import json
import os
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[1] / "data/julia_dec25/blind_review"
SHEETS = {
    "task4": dict(title="Task 4", fields=["item", "question", "gold_answer", "generated_answer", "label", "note"], labels=[
        ["CORRECT", "Matches the reference. Paraphrases, equivalent dates and compatible extra details are fine. For a list, at least half of the items."],
        ["WRONG", "Refuses, says it isn't available, is unrelated or contradicts the reference. Also a relative time such as \"last week\" when the reference gives a specific date or period you can't verify from the reply alone."]]),
    "convomem": dict(title="ConvoMem", fields=["item", "question", "reference", "answer", "label", "comment"], labels=[
        ["equivalent", "The same answer, including valid paraphrases."],
        ["partial", "Gives some of the required information but leaves part out."],
        ["incorrect", "Conflicts with the answer or answers a different question."],
        ["unknown", "Explicitly declines to answer or says there isn't enough evidence."],
        ["ambiguous", "The reference or the reply can't be judged reliably."]])}


def read(path, fields):
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if reader.fieldnames != fields:
        raise SystemExit(f"{path.name} has unexpected columns: {reader.fieldnames}")
    return rows


class Sheet:
    def __init__(self, name, folder=FOLDER):
        self.spec, self.lock = SHEETS[name], threading.Lock()
        self.fields, self.done = self.spec["fields"], folder / f"{name}_completed.csv"
        source = folder / f"{name}.csv"
        if not source.exists():
            raise SystemExit(f"{source} is missing")
        self.rows = read(source, self.fields)
        if self.done.exists():
            saved = read(self.done, self.fields)
            if [[r[f] for f in self.fields[:4]] for r in saved] != [[r[f] for f in self.fields[:4]] for r in self.rows]:
                raise SystemExit(f"{self.done.name} holds different items from {source.name}")
            self.rows = saved
        self.at = {r["item"]: r for r in self.rows}
        if len(self.at) != len(self.rows):
            raise SystemExit("an item number is repeated")

    def view(self):
        item, question, reference, answer, label, note = self.fields
        return dict(title=self.spec["title"], labels=self.spec["labels"], path=str(self.done),
                    rows=[dict(item=r[item], question=r[question], reference=r[reference], answer=r[answer],
                               label=r[label], note=r[note]) for r in self.rows])

    def save(self, item, label, note):
        if label not in [""] + [x[0] for x in self.spec["labels"]]:
            raise ValueError("unknown label")
        with self.lock:
            row = self.at[item]
            row["label"], row[self.fields[5]] = label, str(note)
            out = io.StringIO()
            writer = csv.DictWriter(out, self.fields)
            writer.writeheader()
            writer.writerows(self.rows)
            part = self.done.with_name(self.done.name + ".part")
            with part.open("w", newline="", encoding="utf-8") as f:
                f.write(out.getvalue())
                f.flush()
                os.fsync(f.fileno())
            os.replace(part, self.done)
        return dict(left=sum(not r["label"] for r in self.rows))


def handler(sheet, port):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body, kind="application/json"):
            body = body.encode() if isinstance(body, str) else json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def local(self):
            """Other websites open in the same browser must not be able to read or change the sheet."""
            if self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}"):
                return True
            self.reply(403, {"error": "not allowed"})
            return False

        def do_GET(self):
            if self.local():
                if self.path == "/":
                    self.reply(200, PAGE, "text/html")
                elif self.path == "/rows":
                    self.reply(200, sheet.view())
                else:
                    self.reply(404, {"error": "not found"})

        def do_POST(self):
            if not self.local():
                return
            if self.headers.get("Content-Type") != "application/json" or self.path != "/save":
                return self.reply(403, {"error": "not allowed"})
            try:
                data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                self.reply(200, sheet.save(data["item"], data["label"], data["note"]))
            except (ValueError, KeyError, TypeError) as e:
                self.reply(400, {"error": str(e)})

        def log_message(self, *args):
            pass
    return Handler


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Labeling</title>
<style>
:root{color-scheme:light dark;--bg:#f6f7f8;--panel:#fff;--ink:#1c2126;--soft:#5b6670;--line:#d8dde2;--accent:#1d5f8a;--on:#fff;--bad:#a32626}
@media(prefers-color-scheme:dark){:root{--bg:#15191c;--panel:#1e2428;--ink:#e6eaed;--soft:#9ba7b0;--line:#353e45;--accent:#7dbbe2;--on:#10202b;--bad:#f09a9a}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:17px/1.5 system-ui,sans-serif}
main{max-width:46rem;margin:0 auto;padding:1.5rem 1.25rem 5rem}
.meta,.help{color:var(--soft);font-size:.875rem}
progress{width:100%;height:.5rem;accent-color:var(--accent);margin:.4rem 0 1.25rem}
h1{font-size:1.3rem;line-height:1.4;margin:0 0 1rem;font-weight:600;overflow-wrap:anywhere}
.box{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:.8rem 1rem;margin-bottom:.8rem;white-space:pre-wrap;overflow-wrap:anywhere}
.box b{display:block;font-size:.875rem;color:var(--soft)}
button,textarea{font:inherit;color:inherit;border:1px solid var(--line);background:var(--panel);border-radius:8px}
button{cursor:pointer;padding:.5rem .9rem}
#labels{display:grid;gap:.5rem;margin:1.25rem 0}
#labels button{text-align:left;padding:.65rem .9rem}
#labels small{display:block;color:var(--soft);font-size:.875rem;line-height:1.4}
#labels button[aria-pressed=true]{background:var(--accent);border-color:var(--accent);color:var(--on)}
#labels button[aria-pressed=true] small{color:inherit}
label{font-size:.875rem;font-weight:600}
textarea{width:100%;padding:.5rem .65rem;display:block;resize:vertical}
.row{display:flex;flex-wrap:wrap;gap:.6rem;margin-top:1rem}
:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
#status{min-height:1.5rem;font-size:.875rem;color:var(--soft);margin-top:.6rem}#status.bad{color:var(--bad)}
</style></head><body><main>
<div class="meta" id="meta">Loading</div><progress id="bar" value="0"></progress>
<h1 id="q"></h1><div class="box"><b>Reference answer</b><span id="ref"></span></div><div class="box"><b>Answer to judge</b><span id="ans"></span></div>
<div id="labels" role="group" aria-label="Label"></div>
<label for="note">Note (optional, for unclear ones)</label><textarea id="note" rows="2"></textarea>
<div class="row"><button type="button" id="prev">Previous</button><button type="button" id="next">Next</button><button type="button" id="open">Go to next unlabeled</button></div>
<div id="status" role="status"></div><p class="help">Press the number of a label to pick it and move on. Arrow keys go back and forward.</p>
</main><script>
const el=id=>document.getElementById(id);let d,at=0,timer=null,chain=Promise.resolve()
const say=(t,bad)=>{el('status').textContent=t;el('status').className=bad?'bad':''}
function save(i=at){clearTimeout(timer);timer=null;const r=d.rows[i],body=JSON.stringify({item:r.item,label:r.label,note:r.note});chain=chain.then(async()=>{try{const x=await fetch('/save',{method:'POST',headers:{'Content-Type':'application/json'},body}),j=await x.json();if(!x.ok)throw Error(j.error);say(j.left?'Saved.':'Saved. Every item is labeled.')}catch(e){say('Not saved: '+e.message+'. Is it still running in the terminal?',true)}})}
function show(){const r=d.rows[at],n=d.rows.filter(x=>x.label).length;document.title=d.title+' labeling';el('meta').textContent=`${d.title} · item ${r.item} · ${at+1} of ${d.rows.length} · ${n} labeled`;el('bar').max=d.rows.length;el('bar').value=n
 el('q').textContent=r.question;el('ref').textContent=r.reference;el('ans').textContent=r.answer||'(empty)';el('note').value=r.note
 el('labels').replaceChildren(...d.labels.map(([name,help],i)=>{const b=document.createElement('button'),s=document.createElement('small');b.type='button';s.textContent=help;b.append(`${i+1}. ${name}`,s);b.setAttribute('aria-pressed',r.label===name);b.onclick=()=>pick(i);return b}));scrollTo(0,0)}
function go(i){if(i<0||i>=d.rows.length)return;if(timer)save();at=i;show()}
function pick(i){const r=d.rows[at];r.label=d.labels[i][0];r.note=el('note').value;save();if(at<d.rows.length-1){at++;show()}else show()}
function open(){let i=d.rows.findIndex((r,j)=>j>at&&!r.label);if(i<0)i=d.rows.findIndex(r=>!r.label);i<0?say('Every item is labeled.'):go(i)}
el('note').oninput=()=>{d.rows[at].note=el('note').value;clearTimeout(timer);const i=at;timer=setTimeout(()=>save(i),500)}
el('prev').onclick=()=>go(at-1);el('next').onclick=()=>go(at+1);el('open').onclick=open
addEventListener('keydown',e=>{if(e.target.id==='note'||e.metaKey||e.ctrlKey||e.altKey||e.repeat)return;const n=Number(e.key);if(n>=1&&n<=d.labels.length){e.preventDefault();pick(n-1)}else if(e.key==='ArrowLeft')go(at-1);else if(e.key==='ArrowRight')go(at+1)})
fetch('/rows').then(r=>r.json()).then(x=>{d=x;const i=d.rows.findIndex(r=>!r.label);at=i<0?0:i;show()})
</script></body></html>
"""


def main():
    p = argparse.ArgumentParser(description="Label a blinded sheet in the browser. No model is called.")
    p.add_argument("sheet", choices=SHEETS)
    p.add_argument("--port", type=int, default=8767)
    p.add_argument("--folder", type=Path, default=FOLDER)
    p.add_argument("--no-open", action="store_true")
    a = p.parse_args()
    sheet = Sheet(a.sheet, a.folder)
    try:
        server = ThreadingHTTPServer(("127.0.0.1", a.port), handler(sheet, a.port))
    except OSError as e:
        raise SystemExit(f"port {a.port} can't be used ({e.strerror}). Is the page already open? Otherwise try --port {a.port + 1}")
    url = f"http://127.0.0.1:{a.port}"
    print(f"Labeling page: {url}\nSaving to {sheet.done}\nStop with Ctrl-C. Run the same command to carry on.", flush=True)
    if not a.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
