"""Validate the replayed answers against the retained fields, then package only blinded data."""
from pathlib import Path
import json, csv, zipfile, shutil, sys, hashlib
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'extensions_dec20'))
from transfer import cases, words
work=root/'data/convo_replay25'
out=root/'data/nick_review25'
replay=[json.loads(line) for line in (work/'replayed.jsonl').read_text().splitlines()]
expected=json.loads((root/'extensions_dec20/transfer.json').read_text())
original=list(cases(work/'inputs'))
assert len(replay)==len(original)==len(expected)==86
for i,(r,(q,_,pos,gold),e) in enumerate(zip(replay,original,expected)):
    assert (r['i'],r['question'],r['gold'],e['position'])==(i,q,gold,pos)
    for suffix in ['50','100']:
        assert int(words(r['answer'+suffix])==words(gold))==e['exact'+suffix]
mapping=json.loads((work/'packet/private_key.json').read_text())
assert sorted((i,k) for pairs in mapping.values() for i,k in pairs)==[(i,k) for i in range(86) for k in ['100','50']]
with (work/'packet/nick.csv').open() as f:
    reader=csv.DictReader(f)
    assert reader.fieldnames==['item','question','reference','answer','label','comment']
    rows=list(reader)
assert len(rows)==len(mapping) and set(mapping)=={r['item'] for r in rows}
for row in rows:
    assert row['label']==row['comment']==''
    for i,k in mapping[row['item']]:
        r=replay[i]
        assert (row['question'],row['reference'],row['answer'])==(r['question'],str(r['gold']),r['answer'+k])
    assert not any(v.startswith(('=','+','-','@')) for v in row.values())
assert (work/'packet/nick.csv').read_bytes()==(work/'packet/juli.csv').read_bytes()

out.mkdir(exist_ok=True,mode=0o700)
shutil.copyfile(root/'data/task4_pending/nick.csv',out/'task4.csv')
shutil.copyfile(Path(__file__).with_name('annotation_guide.md'),out/'README.md')
shutil.copyfile(work/'packet/nick.csv',out/'convomem.csv')
files=['README.md','task4.csv','convomem.csv']
dest=root/'data/nick_blind_review25.zip'
with zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_DEFLATED) as z:
    for name in files:
        z.write(out/name,name)
with zipfile.ZipFile(dest) as z:
    assert z.namelist()==files and z.testzip() is None
    assert all(z.read(name)==(out/name).read_bytes() for name in files)
print(json.dumps(dict(replayed=len(replay)*2,unique=len(rows),exact50=sum(r['exact50'] for r in expected),
    exact100=sum(r['exact100'] for r in expected),sha256=hashlib.sha256((work/'replayed.jsonl').read_bytes()).hexdigest()),indent=2))
