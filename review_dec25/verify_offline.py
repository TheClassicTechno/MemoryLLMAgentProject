"""Rebuild and compare the aggregate checks. Local checkout layout in README.md."""
from pathlib import Path
import json, subprocess, sys, hashlib
root=Path(__file__).resolve().parents[1]
review=root/'review_dec25'
py=sys.executable
def sibling(name):
    return root.parent/('MemoryLLMAgentProject'+name)
for script,name,suffix in [('reader','reader','-task4run'),('retention','retention','-learned'),
                           ('chronology','chronology',None),('dates_check','dates_after','-dates-check'),
                           ('verify_trial','trial','-dates-check')]:
    args=[py,review/(script+'.py')]
    if suffix:
        args.append(sibling(suffix))
    fresh=json.loads(subprocess.check_output(args,cwd=root))
    expected=json.loads((review/(name+'.json')).read_text())
    if fresh!=expected:
        raise ValueError(f'{name} differs from snapshot. Check whether the cache or study inputs changed.')
    print(name,'reproduced',flush=True)
for cwd,suite,pattern in [(root,'review_dec25','test*.py'),(root,'chronology_dec21','test*.py'),
                          (root,'KDD2027','test*.py'),(sibling('-task4run'),'tests','test_locomo_reader.py'),
                          (sibling('-dates-check'),'tests','test_longmemeval_dates.py')]:
    subprocess.run([py,'-m','unittest','discover','-s',suite,'-p',pattern],cwd=cwd,check=True)
text=subprocess.check_output(['pdftotext','-layout',root/'KDD2027/main.pdf','-']).decode().split('\f')
assert any('References' in page for page in text[:8])
assert all('??' not in page for page in text)
for fragment in ['LoCoMo reader replay','Transfer and leakage','Paired uncertainty','MultiWOZ','RECITATION','All-pair bounds','Relative dates in notes']:
    assert any(fragment in page for page in text),fragment
print('Compiled PDF text and pagination passed')
