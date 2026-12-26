"""Rebuild archived retrieval grids in isolation. Never overwrite the parent results."""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse, filecmp, os, shutil, subprocess, sys
root=Path(__file__).resolve().parents[1]
studies={
    'synthetic':(['study.py'],['neurips/study_results_task3.json','neurips/per_question_records_task3.jsonl']),
    'squad':(['squad_stream_study.py'],['neurips/squad_stream_results_task3.json']),
    'locomo':(['locomo_stream_study.py'],['naacl/locomo_stream_results_task3.json']),
    'longmemeval':(['longmemeval_stream_study.py','grid'],['extensions/longmemeval_stream_results.json','extensions/longmemeval_stream_records.jsonl'])
}

def run(names):
    with TemporaryDirectory() as tmp:
        work=Path(tmp)
        shutil.copytree(root/'neurips_experiments',work/'neurips_experiments',ignore=shutil.ignore_patterns('__pycache__'))
        (work/'data').symlink_to(root/'data',target_is_directory=True)
        for subdir in ['neurips','naacl','extensions']:
            (work/'results'/subdir).mkdir(parents=True)
        for fn in ['embeddings.npz','embeddings_meta.json','rerank_scores.npz','rerank_scores_meta.json']:
            shutil.copyfile(root/'results/neurips'/fn,work/'results/neurips'/fn)
        for name in dict.fromkeys(names):
            (script,*args),files=studies[name]
            subprocess.run([sys.executable,work/'neurips_experiments'/script,*args],check=True,cwd=work,
                           env=dict(os.environ,HF_HUB_OFFLINE='1'))
            for f in files:
                if not filecmp.cmp(work/'results'/f,root/'results'/f,shallow=False):
                    raise ValueError(f'Byte mismatch in {f}. Compare individual metrics before interpreting.')
                print('Reproduced',f,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('studies',nargs='+',choices=list(studies))
    run(parser.parse_args().studies)
