"""A local page for writing data/longmemeval_dates/reference_sheet.csv by hand. No step here calls a model.

    .venv/bin/python neurips_experiments/longmemeval_dates_sheet_page.py

For each question it shows the support sessions from the dataset, and you type the events the question
needs and their dates. The page itself suggests nothing, but it shows any drafts already saved in the
progress file (see Amendment 5). The page opens in the browser and is only
reachable from this computer. Every change is saved as you type; stop with Ctrl-C and run it again to
carry on. Three files are kept in data/, which git ignores:
    reference_sheet_progress.json  your events, notes and which questions are checked
    reference_sheet.csv            written by "Export the sheet" once every question is checked
    reference_sheet_sources.csv    written with it: the chat and message behind each date, and how it was worked out
Once a full run has started, the sheet's hash is frozen in its protocol and this page stops saving.
"""
import argparse
import json
import os
import re
import threading
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import longmemeval_dates_run as R
from longmemeval_dates_score import SHEET_FIELDS, as_csv

LOG_FIELDS = ["question_id", "event", "correct_date", "session_id", "session_date", "message", "role", "how", "note"]
DAY = r"\d{4}(?:-\d\d(?:-\d\d)?)?"


def date_problem(text):
    """What is wrong with a typed date, or None."""
    text = text.strip()
    if text == "none":
        return None
    if not re.fullmatch(rf"(?:about )?{DAY}(?: to {DAY})?", text):
        return f"'{text}' is not a date such as 2023-05-04, 2023-05, about 2023-05, 2023-05-01 to 2023-05-04, or none"
    for d in re.findall(DAY, text):
        try:
            datetime.strptime(d, {4: "%Y", 7: "%Y-%m", 10: "%Y-%m-%d"}[len(d)])
        except ValueError:
            return f"{d} is not a real date"
    return None


def rows_problem(rows):
    if not rows:
        return "add at least one event"
    for r in rows:
        if not r["event"].strip():
            return "an event has no description"
        if not r["date"].strip():
            return "an event has no date"
        if date_problem(r["date"]):
            return date_problem(r["date"])
        if not r.get("source"):
            return "choose the message each event comes from"
        if not r.get("how", "").strip():
            return "say how you got each date"
    return None


def load_questions(data, cfg):
    """The 118 questions with their support sessions, earliest first."""
    source, out = {x["question_id"]: x for x in data}, []
    for c in R.cases(data, cfg, "full"):
        x, sessions = source[c["id"]], []
        for sid in x["answer_session_ids"]:
            i = x["haystack_session_ids"].index(sid)
            stamp = x["haystack_dates"][i]
            sessions.append(dict(sid=sid, stamp=stamp, day=f"{R.day_of(stamp)}", later=R.timestamp(stamp) > R.timestamp(x["question_date"]),
                                 turns=[dict(role=t["role"], text=t["content"], marked=bool(t.get("has_answer")))
                                        for t in x["haystack_sessions"][i]]))
        out.append(dict(id=c["id"], type=c["type"], question=c["question"], reference=c["reference"],
                        asked=x["question_date"], sessions=sorted(sessions, key=lambda s: R.timestamp(s["stamp"]))))
    return out


class Sheet:
    def __init__(self, questions, private, public):
        self.questions, self.public, self.lock = questions, public, threading.Lock()
        self.ids = {q["id"] for q in questions}
        # Every message a date can come from, as "session id:message number", counting from 1.
        self.sources = {q["id"]: {f"{s['sid']}:{n}": dict(session_id=s["sid"], session_date=s["stamp"], message=n, role=t["role"])
                                  for s in q["sessions"] for n, t in enumerate(s["turns"], 1)} for q in questions}
        self.progress_path, self.csv_path = private / "reference_sheet_progress.json", private / "reference_sheet.csv"
        self.log_path = private / "reference_sheet_sources.csv"

    def read(self):
        return json.loads(self.progress_path.read_text()) if self.progress_path.exists() else {}

    def frozen(self):
        for p in sorted(self.public.glob("*/protocol.json")):
            if json.loads(p.read_text()).get("set") == "full":
                return f"a full run has started ({p.parent.name}), so the sheet can't change any more"
        return None

    def write(self, path, text):
        """Replace the file in one step, so an interrupted save can't leave half a file."""
        part = path.with_name(path.name + ".part")
        with part.open("w", newline="") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(part, path)

    def state(self, mine):
        rows = mine.get("rows", [])
        return dict(rows=rows, checked=bool(mine.get("checked")), note=mine.get("note", ""), problem=rows_problem(rows))

    def everything(self):
        with self.lock:
            saved = self.read()
            return dict(questions=[dict(q, **self.state(saved.get(q["id"], {}))) for q in self.questions],
                        frozen=self.frozen(), path=str(self.progress_path))

    def save(self, q, rows, note="", checked=None):
        if q not in self.ids:
            raise ValueError("unknown question")
        rows = [dict(event=str(r["event"]), date=str(r["date"]), source=str(r.get("source", "")), how=str(r.get("how", ""))) for r in rows]
        if any(r["source"] and r["source"] not in self.sources[q] for r in rows):
            raise ValueError("unknown message")
        rows = [r for r in rows if r["event"].strip() or r["date"].strip()]
        with self.lock:
            if self.frozen():
                raise ValueError(self.frozen())
            saved = self.read()
            mine = saved.setdefault(q, {})
            if rows != mine.get("rows", []):
                mine["checked"] = False  # an edited question has to be checked again
            mine.update(rows=rows, note=str(note))
            problem = rows_problem(rows) if checked else None
            if checked is not None and not problem:
                mine["checked"] = bool(checked)
            self.write(self.progress_path, json.dumps(saved, indent=1, ensure_ascii=False) + "\n")
            if problem:
                raise ValueError(f"not finished yet: {problem}")
            return self.state(mine)

    def export(self):
        with self.lock:
            if self.frozen():
                raise ValueError(self.frozen())
            saved = self.read()
            left = [q["id"] for q in self.questions if not self.state(saved.get(q["id"], {}))["checked"]
                    or rows_problem(saved[q["id"]]["rows"])]
            if left:
                raise ValueError(f"{len(left)} questions are not checked yet")
            rows = [dict(question_id=q["id"], question=q["question"], reference_answer=q["reference"],
                         event=r["event"].strip(), correct_date=r["date"].strip())
                    for q in self.questions for r in saved[q["id"]]["rows"]]
            log = [dict(question_id=q["id"], event=r["event"].strip(), correct_date=r["date"].strip(), how=r["how"].strip(),
                        note=saved[q["id"]].get("note", "").strip(), **self.sources[q["id"]][r["source"]])
                   for q in self.questions for r in saved[q["id"]]["rows"]]
            self.write(self.log_path, as_csv(LOG_FIELDS, log))
            self.write(self.csv_path, as_csv(SHEET_FIELDS, rows))
            return dict(rows=len(rows), path=str(self.csv_path))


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
            if not self.local():
                return
            if self.path == "/":
                self.reply(200, PAGE, "text/html")
            elif self.path == "/questions":
                self.reply(200, sheet.everything())
            else:
                self.reply(404, {"error": "not found"})

        def do_POST(self):
            if not self.local():
                return
            if self.headers.get("Content-Type") != "application/json":
                return self.reply(403, {"error": "not allowed"})
            try:
                data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                if self.path == "/export":
                    return self.reply(200, sheet.export())
                if self.path != "/save":
                    return self.reply(404, {"error": "not found"})
                self.reply(200, sheet.save(data.pop("id"), **data))
            except (ValueError, KeyError, TypeError) as e:
                self.reply(400, {"error": str(e)})

        def log_message(self, *args):
            pass
    return Handler


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Events and dates</title>
<style>
:root{color-scheme:light dark;--bg:#f6f7f8;--panel:#fff;--ink:#1c2126;--soft:#5b6670;--line:#d8dde2;--accent:#1d5f8a;--on:#fff;--flag:#8a4b00;--flagbg:#fff3df;--ok:#22693b;--bad:#a32626;--sel:#e4eef5}
@media(prefers-color-scheme:dark){:root{--bg:#15191c;--panel:#1e2428;--ink:#e6eaed;--soft:#9ba7b0;--line:#353e45;--accent:#7dbbe2;--on:#10202b;--flag:#f0bd73;--flagbg:#35291a;--ok:#7fcb98;--bad:#f09a9a;--sel:#273742}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,sans-serif;display:grid;grid-template-columns:19rem minmax(0,1fr);height:100vh}
nav{border-right:1px solid var(--line);background:var(--panel);display:flex;flex-direction:column;min-height:0}
.top{padding:1rem;border-bottom:1px solid var(--line)}
.top strong{display:block;font-size:1.05rem}
.top button{margin-top:.6rem;width:100%}
#exported{font-size:.875rem;color:var(--soft);margin:.4rem 0 0;overflow-wrap:anywhere}
#list{overflow-y:auto;flex:1;padding:.5rem 0 1rem}
#list button{display:grid;grid-template-columns:1.2rem minmax(0,1fr);gap:.4rem;width:100%;border:0;border-radius:0;background:none;color:inherit;text-align:left;padding:.35rem 1rem;font-size:.875rem}
#list button[aria-current=true]{background:var(--sel)}
#list .q{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
#list .tick{color:var(--ok);font-weight:700}
main{overflow-y:auto;padding:1.75rem 2rem 6rem}
article{max-width:50rem}
.meta,.help{color:var(--soft);font-size:.875rem}
.help{margin:0 0 .6rem}
h1{font-size:1.35rem;line-height:1.35;margin:.4rem 0 .8rem;font-weight:600;text-wrap:pretty}
h2{font-size:1rem;margin:1.75rem 0 .3rem}
.ref{border-top:1px solid var(--line);border-bottom:1px solid var(--line);padding:.8rem 0}
.ref b{display:block;font-size:.875rem}
.session{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:.9rem 1rem;margin:.8rem 0}
.session h3{font-size:1rem;margin:0}
.later{background:var(--flagbg);color:var(--flag);border-radius:6px;padding:.4rem .6rem;font-size:.875rem;margin:.5rem 0}
.turn{margin:.6rem 0;white-space:pre-wrap;overflow-wrap:anywhere}
.turn b{display:block;font-size:.8125rem;color:var(--soft)}
.full .marked{background:var(--sel);border-radius:6px;padding:.4rem .6rem}
summary{cursor:pointer;color:var(--accent);font-size:.875rem;margin-top:.5rem}
.calc{display:flex;flex-wrap:wrap;gap:.4rem;align-items:center;font-size:.875rem;margin-top:.6rem}
.calc input{width:4.5rem;padding:.25rem .4rem}.calc select{padding:.25rem .4rem}
.event{display:grid;grid-template-columns:minmax(0,1fr) 13rem auto auto;gap:.5rem;margin:.8rem 0;padding-bottom:.8rem;border-bottom:1px solid var(--line)}
.event .src{min-width:0}.event .how{grid-column:2/-1}
textarea,input,select,button{font:inherit;color:inherit}
textarea,input,select{border:1px solid var(--line);background:var(--panel);border-radius:6px;padding:.5rem .65rem}
.event input{width:100%}
textarea{width:100%;resize:vertical;display:block}
button{border:1px solid var(--line);background:var(--panel);border-radius:6px;padding:.5rem .9rem;cursor:pointer}
button.main{background:var(--accent);border-color:var(--accent);color:var(--on);font-weight:600}
button:disabled{opacity:.5;cursor:default}
:focus-visible{outline:2px solid var(--accent);outline-offset:1px}
.row{display:flex;flex-wrap:wrap;gap:.6rem;align-items:center;margin-top:1rem}
#status{min-height:1.5rem;font-size:.875rem;color:var(--soft);margin:.6rem 0}
#status.bad{color:var(--bad)}
label{font-size:.875rem;font-weight:600}
#frozen{color:var(--bad);font-weight:600}
@media(max-width:760px){body{grid-template-columns:1fr;grid-template-rows:14rem minmax(0,1fr)}nav{border-right:0;border-bottom:1px solid var(--line)}main{padding:1.25rem 1rem 5rem}.event{grid-template-columns:1fr 1fr}.event .src,.event .how{grid-column:1/-1}}
</style></head><body>
<nav aria-label="Questions"><div class="top"><strong id="count"></strong>
<button type="button" id="export">Export the sheet</button><p id="exported" role="status"></p></div><div id="list"></div></nav>
<main><p id="frozen" hidden></p><article id="card">Loading</article></main>
<script>
const $=(t,props={},...kids)=>{const e=Object.assign(document.createElement(t),props);e.append(...kids);return e}
const byId=id=>document.getElementById(id)
let qs=[],at=0,timer=null,dirty=false,frozen=false,chain=Promise.resolve(true)
const post=async(path,body)=>{let r;try{r=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})}catch{throw Error('the page can’t reach the program. Is it still running in the terminal?')}
 const d=await r.json();if(!r.ok)throw Error(d.error);return d}
const status=(text,bad)=>{const s=byId('status');if(s){s.textContent=text;s.className=bad?'bad':''}}
const typed=()=>[...document.querySelectorAll('.event')].map(r=>({event:r.querySelector('.what').value,date:r.querySelector('.when').value,source:r.querySelector('.src').value,how:r.querySelector('.how').value}))
function edited(){dirty=true;status('Saving');clearTimeout(timer);timer=setTimeout(()=>save(),500)}
// Saves run one after another, so an older one can't land on top of a newer one.
function save(extra){clearTimeout(timer);const i=at,body={id:qs[i].id,rows:typed(),note:byId('note').value,...extra};dirty=false
 chain=chain.then(async()=>{try{Object.assign(qs[i],await post('/save',body));if(i===at&&!dirty){status(qs[i].problem?'Saved. Still to do: '+qs[i].problem+'.':'Saved.');marks()}list();return true}
  catch(e){const part=e.message.startsWith('not finished');if(part)Object.assign(qs[i],{rows:body.rows,note:body.note});else dirty=true;if(i===at)status((part?'Text saved, but not checked: ':'Not saved: ')+e.message,true);return false}});return chain}
function marks(){byId('done').textContent=qs[at].checked?'Checked. Go to next':'Mark checked and go to next'}
function list(){const box=byId('list'),y=box.scrollTop;box.replaceChildren();qs.forEach((e,i)=>{const b=$('button',{type:'button',title:e.question,onclick:()=>go(i)},$('span',{className:'tick',textContent:e.checked?'✓':e.rows.length?'·':''}),$('span',{className:'q',textContent:e.question}));b.setAttribute('aria-current',i===at);b.setAttribute('aria-label',(e.checked?'Checked. ':'')+e.question);box.append(b)});box.scrollTop=y
 byId('count').textContent=`${qs.filter(e=>e.checked).length} of ${qs.length} checked`}
async function go(i){if(i<0||i>=qs.length)return;if(dirty&&!frozen&&!await save())return;at=i;card();list();const c=document.querySelector('#list [aria-current=true]');if(c)c.scrollIntoView({block:'nearest'});document.querySelector('main').scrollTop=0}
async function done(){if(frozen||!await save({checked:true}))return;let n=qs.findIndex((e,j)=>j>at&&!e.checked);if(n<0)n=qs.findIndex(e=>!e.checked);if(n<0)status('Saved. Every question is checked, so you can export the sheet.');else go(n)}
function row(r={event:'',date:''}){const what=$('input',{className:'what',value:r.event,placeholder:'Event',oninput:edited,disabled:frozen}),when=$('input',{className:'when',value:r.date,placeholder:'YYYY-MM-DD',oninput:edited,disabled:frozen})
 const src=$('select',{className:'src',onchange:edited,disabled:frozen},$('option',{value:'',textContent:'Which message is it from?'}),...qs[at].sessions.map((s,i)=>$('optgroup',{label:`Chat ${i+1}, ${s.stamp}`},...s.turns.map((t,n)=>$('option',{value:`${s.sid}:${n+1}`,textContent:`Chat ${i+1}, message ${n+1} (${t.role==='user'?'user':'assistant'}${t.marked?', shown above':''})`})))))
 src.value=r.source||'';const how=$('input',{className:'how',value:r.how||'',title:r.how||'',placeholder:'How you got the date, such as: said "today"',oninput:edited,disabled:frozen})
 src.setAttribute('aria-label','Message it comes from');how.setAttribute('aria-label','How you got the date')
 what.setAttribute('aria-label','Event');when.setAttribute('aria-label','Date it happened')
 const e=$('div',{className:'event'},what,when,$('button',{type:'button',textContent:'No date',title:'The question needs no date for this event',disabled:frozen,onclick:()=>{when.value='none';edited()}}),$('button',{type:'button',textContent:'Remove',disabled:frozen,onclick:()=>{e.remove();edited()}}),src,how);return e}
const who=(t,s)=>`${t.role==='user'?'User':'Assistant'}, message ${s.turns.indexOf(t)+1}`
const turn=(t,s)=>$('div',{className:'turn'+(t.marked?' marked':'')},$('b',{textContent:who(t,s)}),t.text)
function calc(s){const n=$('input',{type:'number',min:0,value:'',oninput:show}),u=$('select',{onchange:show},...['days','weeks','months','years'].map(x=>$('option',{textContent:x}))),dir=$('select',{onchange:show},...['before','after'].map(x=>$('option',{textContent:x}))),out=$('strong')
 n.setAttribute('aria-label','How many');u.setAttribute('aria-label','Unit');dir.setAttribute('aria-label','Before or after')
 function show(){if(n.value===''){out.textContent='';return}const k=Math.floor(Number(n.value))*(dir.value==='before'?-1:1),[y,m,d]=s.day.split('-').map(Number),t=new Date(Date.UTC(y,m-1,d))
  if(u.value==='days'||u.value==='weeks')t.setUTCDate(d+k*(u.value==='weeks'?7:1));else{const w=new Date(Date.UTC(y,m-1+k*(u.value==='years'?12:1),1));w.setUTCDate(Math.min(d,new Date(Date.UTC(w.getUTCFullYear(),w.getUTCMonth()+1,0)).getUTCDate()));t.setTime(w)}
  out.textContent=isNaN(t)?'':'= '+t.toISOString().slice(0,10)+' ('+t.toLocaleDateString('en-GB',{weekday:'long',timeZone:'UTC'})+')'}
 return $('div',{className:'calc'},'Date calculator:',n,u,dir,'this chat',out)}
function session(s,i,all){const m=s.turns.filter(t=>t.marked),box=$('section',{className:'session'},$('h3',{textContent:`Chat ${i+1} of ${all.length}: ${s.stamp}`}))
 if(s.later)box.append($('div',{className:'later',textContent:'This chat is timestamped later than the question, on the same day.'}))
 box.append(...(m.length?m.map(t=>$('div',{className:'turn'},$('b',{textContent:who(t,s)}),t.text)):[$('p',{className:'help',textContent:'The dataset marks no lines in this chat. Open the whole chat to find the event.'})]))
 box.append(calc(s),$('details',{className:'full'},$('summary',{textContent:`Show the whole chat (${s.turns.length} messages)`}),...s.turns.map(t=>turn(t,s))));return box}
function card(){dirty=false;clearTimeout(timer);const e=qs[at],rows=$('div',{id:'rows'},...(e.rows.length?e.rows:[undefined]).map(r=>row(r))),nl=$('label',{textContent:'Your own note (not exported)',htmlFor:'note'})
 byId('card').replaceChildren($('div',{className:'meta',textContent:`${at+1} of ${qs.length} · ${e.id}`}),$('h1',{textContent:e.question}),
  $('div',{className:'ref'},$('b',{textContent:'Asked on'}),e.asked,$('b',{textContent:'Reference answer'}),e.reference),
  $('h2',{textContent:'Chats with the evidence'}),...e.sessions.map(session),
  $('h2',{textContent:'Events the question needs'}),$('p',{className:'help',textContent:'One row per event, with the date it really happened. If you can’t tell the exact day, use 2023-05 or about 2023-05. For a span, use 2023-05-01 to 2023-05-04. Then pick the message it comes from and say how you got the date.'}),rows,
  $('button',{type:'button',textContent:'Add another event',disabled:frozen,onclick:()=>{const r=row();byId('rows').append(r);r.querySelector('.what').focus()}}),
  $('div',{className:'row'},$('button',{id:'done',className:'main',type:'button',onclick:done,disabled:frozen}),$('button',{type:'button',textContent:'Previous',onclick:()=>go(at-1)}),$('button',{type:'button',textContent:'Skip for now',onclick:()=>go(at+1)})),
  $('div',{id:'status',role:'status'}),nl,$('textarea',{id:'note',rows:2,value:e.note,oninput:edited,disabled:frozen}))
 marks()}
byId('export').onclick=async()=>{const s=byId('exported');if(dirty&&!await save())return;await chain;try{const d=await post('/export',{});s.textContent=`Exported ${d.rows} events to ${d.path}`}catch(e){s.textContent='Not exported: '+e.message}}
addEventListener('keydown',e=>{if((e.metaKey||e.ctrlKey)&&e.key==='Enter'){e.preventDefault();done()}})
addEventListener('beforeunload',e=>{if(dirty&&!frozen){save();e.preventDefault()}})
fetch('/questions').then(r=>r.json()).then(d=>{qs=d.questions;frozen=!!d.frozen;if(frozen){byId('frozen').hidden=false;byId('frozen').textContent='Read only: '+d.frozen+'.'}
 const i=qs.findIndex(e=>!e.checked);at=i<0?0:i;card();list()})
</script></body></html>
"""


def main():
    p = argparse.ArgumentParser(description="Write the event and date sheet in the browser. No model is called.")
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--private", type=Path, default=R.PRIVATE, help="folder the sheet is saved in")
    p.add_argument("--dataset", type=Path, default=R.DATASET)
    p.add_argument("--no-open", action="store_true", help="don't open the browser")
    a = p.parse_args()
    cfg = R.load_config()
    if not a.dataset.exists() or R.sha256(a.dataset) != cfg["dataset_sha256"]:
        R.stop(f"the dataset is missing or not the expected version: {a.dataset}")
    print("Loading the dataset", flush=True)
    a.private.mkdir(parents=True, exist_ok=True)
    sheet = Sheet(load_questions(json.loads(a.dataset.read_text()), cfg), a.private, R.PUBLIC)
    try:
        server = ThreadingHTTPServer(("127.0.0.1", a.port), handler(sheet, a.port))
    except OSError as e:
        R.stop(f"port {a.port} can't be used ({e.strerror}). Is the page already open? Otherwise try --port {a.port + 1}")
    url = f"http://127.0.0.1:{a.port}"
    print(f"Event and date page: {url}\nSaving to {sheet.progress_path}\nStop with Ctrl-C. Run the same command to carry on.", flush=True)
    if not a.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
