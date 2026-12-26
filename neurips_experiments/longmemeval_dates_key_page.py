"""A local page for finishing data/longmemeval_dates/answer_key.json by hand. No step here calls a model.

    .venv/bin/python neurips_experiments/longmemeval_dates_key_page.py

Run `longmemeval_dates_score.py draft-key` first. The page opens in the browser and is only reachable
from this computer. Every change is saved to answer_key.json as you type; stop with Ctrl-C and run it
again to carry on. Three more files are kept next to the key, all ignored by git:
    answer_key_draft.json     the untouched draft, copied the first time this runs
    answer_key_progress.json  which entries are checked, and your own notes
    answer_key_flags.json     optional, {question id: [[level, text], ...]}, shown next to the entry
Once a full run has started, the key's hash is frozen in its protocol and this page stops saving.
"""
import argparse
import json
import os
import re
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import longmemeval_dates_run as R
from longmemeval_dates_score import decide, entry_problem

KINDS = {"count": ["count"], "order": ["pick", "list", "text"], "other": ["text", "pick", "list", "count"]}
FIELDS = {"count": ("accepts",), "pick": ("correct", "others"), "list": ("items",), "text": ()}


def lines(text):
    return [x.strip() for x in str(text).splitlines() if x.strip()]


def parse(entry, kind, raw):
    """The entry with the typed text put in. Raises ValueError with a message for the page."""
    if kind not in KINDS[entry["type"]]:
        raise ValueError(f"kind {kind} does not fit type {entry['type']}")
    out = {k: entry[k] for k in ("question", "reference", "type")}
    out.update(variants=lines(raw.get("variants", "")), kind=kind)
    if kind == "count":
        out["accepts"] = []
        for x in lines(raw.get("accepts", "")):
            m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(day|week|month|year)s?", x.lower())
            if not m:
                raise ValueError(f"'{x}' is not a number and a unit, such as 21 days")
            out["accepts"].append([float(m[1]) if "." in m[1] else int(m[1]), m[2]])
    elif kind == "pick":
        out.update(correct=lines(raw.get("correct", "")), others=lines(raw.get("others", "")))
    elif kind == "list":
        out["items"] = [[n.strip() for n in x.split("|") if n.strip()] for x in lines(raw.get("items", ""))]
    return out


def typed(entry):
    """The entry as the text shown in the boxes, the reverse of parse."""
    raw = {"variants": "\n".join(entry.get("variants", []))}
    raw["accepts"] = "\n".join(f"{n} {u}{'' if n == 1 else 's'}" for n, u in entry.get("accepts", []))
    raw["items"] = "\n".join(" | ".join(i) for i in entry.get("items", []))
    raw.update({f: "\n".join(entry.get(f, [])) for f in ("correct", "others")})
    return raw


class Key:
    def __init__(self, private, public):
        self.private, self.public, self.lock = private, public, threading.Lock()
        self.path, self.draft_path = private / "answer_key.json", private / "answer_key_draft.json"
        self.progress_path, self.flags_path = private / "answer_key_progress.json", private / "answer_key_flags.json"
        if not self.path.exists():
            R.stop(f"{self.path} is missing. Run `longmemeval_dates_score.py draft-key` first")
        if not self.draft_path.exists():
            R.write_new(self.draft_path, self.path.read_text())
        self.draft = json.loads(self.draft_path.read_text())
        if set(self.draft) != set(self.read()):
            R.stop("answer_key.json and answer_key_draft.json hold different questions")
        # Fixed by the draft, so entries don't move while you work.
        self.order = sorted(self.draft, key=lambda q: entry_problem(self.draft[q]) is None)

    def read(self):
        return json.loads(self.path.read_text())

    def progress(self):
        return json.loads(self.progress_path.read_text()) if self.progress_path.exists() else {}

    def frozen(self):
        for p in sorted(self.public.glob("*/protocol.json")):
            if json.loads(p.read_text()).get("set") == "full":
                return f"a full run has started ({p.parent.name}), so the answer key can't change any more"
        return None

    def write(self, path, data):
        """Replace the file in one step, so an interrupted save can't leave half a file."""
        part = path.with_name(path.name + ".part")
        with part.open("w") as f:
            f.write(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(part, path)

    def view(self, q, key, progress):
        p = progress.get(q, {})
        return dict(id=q, question=key[q]["question"], reference=key[q]["reference"], type=key[q]["type"],
                    kind=key[q]["kind"], kinds=KINDS[key[q]["type"]], typed=typed(key[q]), problem=entry_problem(key[q]),
                    to_fill=entry_problem(self.draft[q]) is not None, changed=key[q] != self.draft[q],
                    checked=bool(p.get("checked")), note=p.get("note", ""))

    def everything(self):
        with self.lock:
            key, progress = self.read(), self.progress()
            flags = json.loads(self.flags_path.read_text()) if self.flags_path.exists() else {}
            return dict(entries=[dict(self.view(q, key, progress), flags=flags.get(q, [])) for q in self.order],
                        frozen=self.frozen(), path=str(self.path))

    def save(self, q, kind=None, raw=None, reset=False, checked=None, note=None):
        with self.lock:
            if self.frozen():
                raise ValueError(self.frozen())
            key, progress = self.read(), self.progress()
            mine = progress.setdefault(q, {})
            entry = self.draft[q] if reset else parse(key[q], kind, raw) if raw is not None else key[q]
            if entry != key[q]:
                key[q] = entry
                mine["checked"] = False  # an edited entry has to be checked again
                self.write(self.path, key)
            if note is not None:
                mine["note"] = note
            if checked is not None:
                if checked and entry_problem(key[q]):
                    self.write(self.progress_path, progress)
                    raise ValueError(f"not finished yet: {entry_problem(key[q])}")
                mine["checked"] = checked
            self.write(self.progress_path, progress)
            return self.view(q, key, progress)

    def test(self, q, answer):
        entry = self.read()[q]
        if entry_problem(entry):
            raise ValueError("finish the entry first")
        return {"verdict": {True: "right", False: "wrong", None: "person"}[decide(answer, entry)]}


def handler(key, port):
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
            """Other websites open in the same browser must not be able to read or change the key."""
            if self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}"):
                return True
            self.reply(403, {"error": "not allowed"})
            return False

        def do_GET(self):
            if not self.local():
                return
            if self.path == "/":
                self.reply(200, PAGE, "text/html")
            elif self.path == "/entries":
                self.reply(200, key.everything())
            else:
                self.reply(404, {"error": "not found"})

        def do_POST(self):
            if not self.local():
                return
            if self.headers.get("Content-Type") != "application/json":
                return self.reply(403, {"error": "not allowed"})
            try:
                data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                q = data.pop("id")
                if q not in key.draft:
                    raise ValueError("unknown question")
                step = {"/save": key.save, "/test": key.test}[self.path]
                self.reply(200, step(q, **data))
            except (ValueError, KeyError, TypeError) as e:
                self.reply(400, {"error": str(e)})

        def log_message(self, *args):
            pass
    return Handler


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Answer key</title>
<style>
:root{color-scheme:light dark;--bg:#f6f7f8;--panel:#fff;--ink:#1c2126;--soft:#5b6670;--line:#d8dde2;--accent:#1d5f8a;--on:#fff;--flag:#8a4b00;--flagbg:#fff3df;--ok:#22693b;--bad:#a32626;--sel:#e4eef5}
@media(prefers-color-scheme:dark){:root{--bg:#15191c;--panel:#1e2428;--ink:#e6eaed;--soft:#9ba7b0;--line:#353e45;--accent:#7dbbe2;--on:#10202b;--flag:#f0bd73;--flagbg:#35291a;--ok:#7fcb98;--bad:#f09a9a;--sel:#273742}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,sans-serif;display:grid;grid-template-columns:19rem minmax(0,1fr);height:100vh}
nav{border-right:1px solid var(--line);background:var(--panel);display:flex;flex-direction:column;min-height:0}
.top{padding:1rem;border-bottom:1px solid var(--line)}
.top strong{display:block;font-size:1.05rem}
.top span{color:var(--soft);font-size:.875rem}
select{margin-top:.6rem;width:100%}
#list{overflow-y:auto;flex:1;padding-bottom:1rem}
#list h2{font-size:.8125rem;font-weight:600;color:var(--soft);margin:1rem 1rem .3rem}
#list button{display:grid;grid-template-columns:1.2rem minmax(0,1fr) auto;gap:.4rem;width:100%;border:0;border-radius:0;background:none;color:inherit;text-align:left;padding:.35rem 1rem;font-size:.875rem;font-weight:400}
#list button[aria-current=true]{background:var(--sel)}
#list .q{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
#list .tick{color:var(--ok);font-weight:700}
#list .fl{color:var(--flag);font-size:.8125rem}
main{overflow-y:auto;padding:1.75rem 2rem 6rem}
article{max-width:46rem}
.meta{color:var(--soft);font-size:.875rem}
h1{font-size:1.35rem;line-height:1.35;margin:.4rem 0 1.25rem;font-weight:600;text-wrap:pretty}
.ref{border-top:1px solid var(--line);border-bottom:1px solid var(--line);padding:.8rem 0;margin-bottom:1.25rem}
.ref b,label{display:block;font-size:.875rem;font-weight:600}
.flags{background:var(--flagbg);border-radius:6px;padding:.8rem 1rem;margin-bottom:1.25rem}
.flags p{margin:0}.flags p+p{margin-top:.6rem}.flags b{color:var(--flag)}
.field{margin-bottom:1.1rem}
.help{color:var(--soft);font-size:.875rem;margin:0 0 .35rem}
textarea,input,select,button{font:inherit;color:inherit}
textarea,input,select{border:1px solid var(--line);background:var(--panel);border-radius:6px;padding:.5rem .65rem}
textarea,input{width:100%}
textarea{resize:vertical;display:block}
button{border:1px solid var(--line);background:var(--panel);border-radius:6px;padding:.5rem .9rem;cursor:pointer}
button.main{background:var(--accent);border-color:var(--accent);color:var(--on);font-weight:600}
button:disabled{opacity:.5;cursor:default}
:focus-visible{outline:2px solid var(--accent);outline-offset:1px}
.row{display:flex;flex-wrap:wrap;gap:.6rem;align-items:center}
#status{min-height:1.5rem;font-size:.875rem;color:var(--soft);margin:.6rem 0 1.5rem}
#status.bad{color:var(--bad)}
.try{border-top:1px solid var(--line);padding-top:1.1rem}
.try .row input{flex:1;min-width:12rem;width:auto}
#verdict{font-size:.9375rem;margin:.5rem 0 1.1rem;min-height:1.5rem}
#frozen{color:var(--bad);font-weight:600}
@media(max-width:760px){body{grid-template-columns:1fr;grid-template-rows:14rem minmax(0,1fr)}nav{border-right:0;border-bottom:1px solid var(--line)}main{padding:1.25rem 1rem 5rem}}
</style></head><body>
<nav aria-label="Entries"><div class="top"><strong id="count"></strong><span id="left"></span>
<select id="filter" aria-label="Show"><option value="all">Show all entries</option><option value="open">Show entries not checked yet</option><option value="flag">Show flagged entries</option></select></div>
<div id="list"></div></nav>
<main><p id="frozen" hidden></p><article id="card">Loading</article></main>
<script>
const $=(t,props={},...kids)=>{const e=Object.assign(document.createElement(t),props);e.append(...kids);return e}
const byId=id=>document.getElementById(id)
const TYPES={count:'Counting',order:'Order',other:'Other'}
const KINDS={count:'An amount of time',pick:'Pick one option',list:'A full list in order',text:'Text'}
const HELP={
 accepts:['Accepted amounts','One per line, such as 21 days. Only the exact amounts listed count as right. Weeks and days are converted; months and years are not.'],
 correct:['Names of the right option','One per line. Include the short names a reply might use. A longer reply that names only a wrong option goes to a person.'],
 others:['Names of the wrong options','One per line.'],
 items:['Items in the right order','One item per line, first to last. Separate different names for the same item with |. If a reply uses two names of one item, a person decides.'],
 variants:['Whole answers that are right as they stand','One per line. Optional, except for text entries. Capitals and punctuation are ignored.']}
const FIELDS={count:['accepts','variants'],pick:['correct','others','variants'],list:['items','variants'],text:['variants']}
const VERDICT={right:'Scored right by the code.',wrong:'Scored wrong by the code.',person:'The code can’t decide. A person would.'}
let entries=[],at=0,timer=null,dirty=false,frozen=false,chain=Promise.resolve(true)
const post=async(path,body)=>{let r;try{r=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})}catch{throw Error('the page can’t reach the program. Is it still running in the terminal?')}
 const d=await r.json();if(!r.ok)throw Error(d.error);return d}
const status=(text,bad)=>{const s=byId('status');if(s){s.textContent=text;s.className=bad?'bad':''}}
const kindNow=()=>byId('kind')?byId('kind').value:entries[at].kind
function values(){const raw={};for(const f of FIELDS[kindNow()])raw[f]=byId('f-'+f).value;return{id:entries[at].id,kind:kindNow(),raw,note:byId('note').value}}
function edited(){dirty=true;status('Saving');clearTimeout(timer);timer=setTimeout(()=>save(),500)}
// Saves run one after another, so an older one can't land on top of a newer one.
function save(extra){clearTimeout(timer);const body={...(extra&&extra.reset?{id:entries[at].id}:values()),...extra},i=at;dirty=false
 chain=chain.then(async()=>{try{Object.assign(entries[i],await post('/save',body));if(i===at&&!dirty){status(entries[i].problem?'Saved. Still to fill in: '+entries[i].problem+'.':'Saved.');marks()}list();return true}
  catch(e){dirty=true;if(i===at)status((e.message.startsWith('not finished')?'Text saved, but not checked: ':'Not saved: ')+e.message,true);return false}});return chain}
function marks(){const e=entries[at];byId('done').textContent=e.checked?'Checked. Go to next':'Mark checked and go to next';byId('undo').hidden=!e.checked;byId('reset').disabled=!e.changed||frozen}
const shown=()=>{const f=byId('filter').value;return entries.map((e,i)=>i).filter(i=>f==='all'||(f==='open'?!entries[i].checked:entries[i].flags.length))}
function list(){const box=byId('list'),y=box.scrollTop;box.replaceChildren();let head=null
 for(const i of shown()){const e=entries[i],h=e.to_fill?'Need filling in':'Already drafted'
  if(h!==head){head=h;const g=entries.filter(x=>x.to_fill===e.to_fill);box.append($('h2',{textContent:`${h}: ${g.filter(x=>x.checked).length} of ${g.length} checked`}))}
  const b=$('button',{type:'button',title:e.question,onclick:()=>go(i)},$('span',{className:'tick',textContent:e.checked?'✓':''}),$('span',{className:'q',textContent:e.question}),$('span',{className:'fl',textContent:e.flags.length?'flag':''}))
  b.setAttribute('aria-current',i===at);b.setAttribute('aria-label',(e.checked?'Checked. ':'')+(e.flags.length?'Flagged. ':'')+e.question);box.append(b)}
 if(!box.children.length)box.append($('h2',{textContent:'Nothing to show here'}))
 box.scrollTop=y
 const n=entries.filter(e=>e.checked).length,todo=entries.filter(e=>e.problem).length
 byId('count').textContent=`${n} of ${entries.length} checked`;byId('left').textContent=todo?`${todo} still need filling in`:'Every entry is filled in'}
async function go(i){if(i==null||i<0||i>=entries.length)return;if(dirty&&!frozen&&!await save())return;at=i;card();list();const c=document.querySelector('#list [aria-current=true]');if(c)c.scrollIntoView({block:'nearest'});document.querySelector('main').scrollTop=0}
const step=d=>{const s=shown();return d>0?s.find(i=>i>at):s.filter(i=>i<at).pop()}
async function done(){if(frozen)return;const i=at;if(!await save({checked:true}))return;const next=entries.findIndex((e,j)=>j>i&&!e.checked&&shown().includes(j));if(next>=0)return go(next)
 const rest=entries.findIndex(e=>!e.checked);if(rest<0)status('Saved. All entries are checked.');else if(byId('filter').value==='flag')status('Saved. No unchecked flagged entries after this one.');else go(rest)}
function fields(){const box=byId('fields');const e=entries[at];box.replaceChildren()
 for(const f of FIELDS[kindNow()]){const v=e.typed[f]||'',t=$('textarea',{id:'f-'+f,value:v,rows:Math.max(f==='items'?4:2,v.split('\n').length+1),oninput:edited,disabled:frozen})
  t.setAttribute('aria-describedby','h-'+f);const l=$('label',{textContent:HELP[f][0]});l.htmlFor='f-'+f;box.append($('div',{className:'field'},l,$('p',{className:'help',id:'h-'+f,textContent:HELP[f][1]}),t))}}
function card(){dirty=false;clearTimeout(timer);const e=entries[at],c=byId('card');c.replaceChildren($('div',{className:'meta',textContent:`${at+1} of ${entries.length} · ${TYPES[e.type]} · ${e.id}`}),$('h1',{textContent:e.question}),$('div',{className:'ref'},$('b',{textContent:'Reference answer'}),e.reference))
 if(e.flags.length)c.append($('div',{className:'flags'},...e.flags.map(([level,text])=>$('p',{},$('b',{textContent:level+': '}),text))))
 if(e.kinds.length>1){const s=$('select',{id:'kind',disabled:frozen,onchange:()=>{fields();edited()}},...e.kinds.map(k=>$('option',{value:k,textContent:KINDS[k],selected:k===e.kind})));s.style.width='auto';s.style.marginTop='0';const l=$('label',{textContent:'Kind of entry'});l.htmlFor='kind';c.append($('div',{className:'field'},l,s))}
 c.append($('div',{id:'fields'}))
 fields()
 c.append($('div',{className:'row'},$('button',{id:'done',className:'main',type:'button',onclick:done,disabled:frozen}),$('button',{type:'button',textContent:'Previous',onclick:()=>go(step(-1))}),$('button',{type:'button',textContent:'Skip for now',onclick:()=>go(step(1))}),
  $('button',{id:'undo',type:'button',textContent:'Uncheck',disabled:frozen,onclick:()=>save({checked:false})}),
  $('button',{id:'reset',type:'button',textContent:'Go back to the draft',onclick:async()=>{if(await save({reset:true}))card(),status('Back to the draft.')}})),
  $('div',{id:'status',role:'status',textContent:e.problem?'Still to fill in: '+e.problem+'.':''}))
 const input=$('input',{id:'try',autocomplete:'off',onkeydown:x=>{if(x.key==='Enter'&&!x.metaKey&&!x.ctrlKey)trial()}}),l=$('label',{textContent:'Try a reply'});l.htmlFor='try'
 const nl=$('label',{textContent:'Your own note'});nl.htmlFor='note'
 c.append($('div',{className:'try'},l,$('p',{className:'help',textContent:'See how the scoring code would treat a reply. Nothing here is saved.'}),$('div',{className:'row'},input,$('button',{type:'button',textContent:'Try',onclick:trial})),$('div',{id:'verdict',role:'status'}),
  $('div',{className:'field'},nl,$('p',{className:'help',textContent:'Saved next to the key, not in it.'}),$('textarea',{id:'note',rows:2,value:e.note,oninput:edited,disabled:frozen}))))
 marks()}
async function trial(){const v=byId('verdict'),answer=byId('try').value;if(!answer.trim())return;if(dirty&&!frozen&&!await save()){v.textContent='Fix the entry first.';return}
 try{v.textContent=VERDICT[(await post('/test',{id:entries[at].id,answer})).verdict]}catch(e){v.textContent='Can’t try it: '+e.message}}
byId('filter').onchange=()=>list()
addEventListener('keydown',e=>{if((e.metaKey||e.ctrlKey)&&e.key==='Enter'){e.preventDefault();done()}})
addEventListener('beforeunload',e=>{if(dirty&&!frozen){save();e.preventDefault()}})
fetch('/entries').then(r=>r.json()).then(d=>{entries=d.entries;frozen=!!d.frozen;if(frozen){byId('frozen').hidden=false;byId('frozen').textContent='Read only: '+d.frozen+'.'}
 const i=entries.findIndex(e=>!e.checked);go(i<0?0:i)})
</script></body></html>
"""


def main():
    p = argparse.ArgumentParser(description="Finish the answer key in the browser. No model is called.")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--private", type=Path, default=R.PRIVATE, help="folder with answer_key.json")
    p.add_argument("--no-open", action="store_true", help="don't open the browser")
    a = p.parse_args()
    key = Key(a.private, R.PUBLIC)
    try:
        server = ThreadingHTTPServer(("127.0.0.1", a.port), handler(key, a.port))
    except OSError as e:
        R.stop(f"port {a.port} can't be used ({e.strerror}). Is the page already open? Otherwise try --port {a.port + 1}")
    url = f"http://127.0.0.1:{a.port}"
    print(f"Answer key page: {url}\nSaving to {key.path}\nStop with Ctrl-C. Run the same command to carry on.", flush=True)
    if not a.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
