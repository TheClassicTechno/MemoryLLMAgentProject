"""Build from an explicit allowlist and test in an empty directory."""
from pathlib import Path
from tempfile import TemporaryDirectory
import re,hashlib,zipfile,subprocess,sys,json
root=Path(__file__).resolve().parents[1]
output=root/'review_dec27/anonymous-reproduction.zip'
files={}
for pattern in """jan02/check.py jan02/results.json jan02/evidence.py
review_dec27/reproduce.py review_dec27/check.py review_dec27/paired.py review_dec27/paired_protocol.md review_dec27/finish_reader.py
review_dec25/paired_counts.py review_dec25/paired_counts.json review_dec25/reader.json review_dec25/refit_counts.json review_dec25/refit.json review_dec25/token_audit.json review_dec25/random_control.json
chronology_dec21/matched.json chronology_dec21/matched.py chronology_dec21/replay.py chronology_dec21/results.json
NAACL/submission/chronology.tex NAACL/submission/tables/*.tex
results/naacl/locomo_per_conversation.json results/naacl/locomo_stream_results*.json
results/neurips/study_results.json results/neurips/squad_stream_results.json results/extensions/longmemeval_stream_results.json
results/learned/longmemeval_split.json
neurips_experiments/study.py neurips_experiments/check_naacl_tables.py neurips_experiments/locomo_reader_study.py neurips_experiments/llm_answer_study.py neurips_experiments/llm_answer_study_ollama.py neurips_experiments/locomo_stream_study.py
requirements.txt""".split():
    paths=list(root.glob(pattern))
    assert paths,pattern
    for p in paths:
        text=p.read_text()
        if p.suffix=='.tex':
            text=''.join(line for line in text.splitlines(True) if not line.lstrip().startswith('%'))
        text=re.sub(r'/Users/[^ ]+/bin/python3','python3',text)
        files[p.relative_to(root).as_posix()]=text
p=root/'results/extensions/longmemeval_stream_records.jsonl'
rows=[]
for line in p.open():
    x=json.loads(line)
    if x['K']==50 and x['retention_rule'] in ('keep_all','recency') and x['selection'] in ('dense','recency'):
        rows.append(json.dumps({k:x[k] for k in ['qid','K','retention_rule','selection','ret_all','rec_all']}))
assert len(rows)==1880
files[p.relative_to(root).as_posix()]='\n'.join(rows)+'\n'
files['README.md']="""# Anonymous supplementary checks

Run python jan02/check.py for the exploratory F1 and exact-match comparisons and evidence groups. This verifies aggregate arithmetic. The private prompts and responses needed to reconstruct group assignments are excluded.

Unpack and run python review_dec27/reproduce.py from this directory with NumPy 2.0.2 and Python 3.9 or later. No network calls, private records, model downloads or API keys are needed for this check. The script validates file hashes, nine result tables, paired reader contrasts and missing-label bounds, coverage and transfer intervals, and matched retrieval results.

The original six-arm reader study and the chronological five-arm follow-up use different endpoints. Paired reader counts in review_dec25 concern the earlier automated judge only. The follow-up measures lexical scores and annotated turn exposure. No independent human validation is inferred. Per-conversation totals support cluster bootstrapping, not a fresh evaluation of model outputs.

## Optional regeneration

Full regeneration requires separately obtained inputs, permissions and extra dependencies. See requirements.txt. For the chronological reader use upstream LoCoMo locomo10.json in data/locomo, all-mpnet-base-v2, local Ollama 0.40.23 and the pinned Qwen3.5 9B digest. Run python review_dec27/paired.py then python review_dec27/finish_reader.py. This generates all unique prompts from scratch. Saved records stay in data/paired27. Exact model generations can vary by hardware. The study used cached identical prompts where available. Never distribute raw conversations, keys or answer records without authorization.

For the timestamp analysis supply longmemeval_s_cleaned.json and the original MPNet vectors in data/longmemeval. Run python chronology_dec21/matched.py to print the replay. This archive contains the selected original hit indicators and per-question counts but omits the large embeddings, upstream text and model weights. It does not reproduce every experiment in the manuscript.
"""
if (root/'review_dec27/reader_results.json').exists():
    for name in ['reader_results.json','reader_totals.json']:
        files['review_dec27/'+name]=(root/'review_dec27'/name).read_text()
else:
    files['README.md']+='\nThe follow-up is running. Its outcome files are absent from this build.\n'
files['SHA256SUMS']=''.join(hashlib.sha256(v.encode()).hexdigest()+'  '+n+'\n' for n,v in sorted(files.items()))
with TemporaryDirectory() as tmp:
    candidate=Path(tmp)/'artifact.zip'
    with zipfile.ZipFile(candidate,'w') as z:
        for n,v in sorted(files.items()):
            bad=re.search(r'/Users/|julih|Nicholas Thiery|Juli Huang|theclassictechno|MemoryLLMAgentProject|stanford university|Singapore American School|AIza[\w-]{30}',v,re.I)
            assert not bad,(n,bad.group() if bad else '')
            z.writestr(zipfile.ZipInfo(n),v.encode(),compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(candidate) as z:z.extractall(tmp)
    subprocess.run([sys.executable,'review_dec27/reproduce.py'],cwd=tmp,check=True)
    subprocess.run([sys.executable,'-c',"import sys;sys.path.insert(0,'review_dec27'); import finish_reader"],cwd=tmp,check=True)
    subprocess.run([sys.executable,'jan02/check.py'],cwd=tmp,check=True)
    output.write_bytes(candidate.read_bytes())
    print(len(files),'archive entries verified')
