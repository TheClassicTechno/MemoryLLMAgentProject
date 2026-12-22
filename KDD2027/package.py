"""Build a private review candidate for the two sensitivity analyses only."""
import hashlib,json,zipfile
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]

def package(dest):
    files={n:(BASE/n).read_bytes() for n in [
        "NAACL/submission/chronology.tex","chronology_dec21/README.md","chronology_dec21/replay.py","chronology_dec21/results.json",
        "chronology_dec21/test_replay.py","chronology_dec21/persona.py","chronology_dec21/persona.json",
        "chronology_dec21/test_persona.py","extensions_dec20/fetch.py","extensions_dec20/memory_checked.json"]}
    name="results/extensions/longmemeval_stream_records.jsonl"
    records=[]
    for raw in (BASE/name).read_text().splitlines():
        r=json.loads(raw)
        if r['K']==50 and r['retention_rule'] in ('keep_all','recency') and r['selection'] in ('dense','recency'):
            records.append({k:r[k] for k in ('qid','K','retention_rule','selection','rec_all')})
    if len(records)!=1880 or len({(r["qid"],r["retention_rule"],r["selection"]) for r in records})!=1880:
        raise ValueError('Unexpected outcomes')
    files[name]=''.join(json.dumps(r)+'\n' for r in records).encode()
    files['README.md']=b"""Private release candidate. Two appendix analyses only.
See chronology_dec21/README.md. The original embedding builder is in the parent repository. Supply external datasets and the frozen cache separately. No text histories or embeddings are included. Permissions review pending.
Run python -m unittest discover -s chronology_dec21 and shasum -a 256 -c SHA256SUMS.
"""
    files['SHA256SUMS']=''.join(hashlib.sha256(data).hexdigest()+'  '+n+'\n' for n,data in sorted(files.items())).encode()
    with zipfile.ZipFile(dest,'w') as z:
        for n,data in sorted(files.items()):
            z.writestr(zipfile.ZipInfo(n),data,compress_type=zipfile.ZIP_DEFLATED)

if __name__=='__main__':package(BASE/'KDD2027'/'private-sensitivity.zip')
