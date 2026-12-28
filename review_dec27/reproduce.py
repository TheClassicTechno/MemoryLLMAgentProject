"""Offline verification from anonymous aggregates. No network or model calls."""
from pathlib import Path
import sys,subprocess,hashlib,json,random
import numpy as np
root=Path(__file__).resolve().parents[1]
def read(name):
    return json.loads((root/name).read_text())
def run():
    if not __debug__: raise RuntimeError('Enable assertions')
    for line in (root/'SHA256SUMS').read_text().splitlines():
        sha,name=line.split('  ',1)
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==sha,name
    for path in ['neurips_experiments/check_naacl_tables.py','review_dec25/paired_counts.py','review_dec27/check.py']:
        subprocess.run([sys.executable,root/path],check=True,cwd=root)
    trace=read('review_dec25/token_audit.json')
    rows=trace['trace']
    assert all(r['used']<=r['cap']<r['next_total'] for r in rows)
    x=np.array([[r[k] for k in ['n','raw','derived']] for r in rows])
    assert list(x.sum(axis=0))==[1122,101,324]
    ids=np.random.default_rng(42).choice(10,(10000,10))
    n,b,a=x[ids].sum(axis=1).T
    np.testing.assert_allclose(np.percentile(100*(a-b)/n,[2.5,97.5]),trace['ci95'])
    for arm,g in read('review_dec25/refit_counts.json').items():
        expected=read('review_dec25/refit.json')[arm]
        x=np.array([[r[t] for t in ['n','hits','oracle']] for r in g])
        n,h,o=x.sum(axis=0)
        assert n==1122 and h/n==expected['retention'] and (o-h)/n==expected['gap']
        ids=np.random.default_rng(1).integers(0,10,(2000,10))
        n,h,o=x[ids].sum(axis=1).T
        for z,k in [(h,'ci'),(o-h,'gap_ci')]:
            np.testing.assert_allclose(np.percentile(z/n,[2.5,97.5]),expected[k])
    print('Token budgets and both learned retention transfers verified')
    if (root/'review_dec27/reader_results.json').exists():
        totals=read('review_dec27/reader_totals.json')
        stats=read('review_dec27/reader_results.json')['metrics']
        assert len(totals)==150 and len(stats)==5
        rng=random.Random(2)
        idx=np.array([[rng.randrange(10) for _ in range(10)] for _ in range(2000)])
        for metric in ['f1','exact','hit']:
            def groups(a):
                rows=sorted((c,n,s) for arm,m,c,n,s in totals if m==metric and arm==a)
                assert [r[0] for r in rows]==list(range(10))
                return np.array(rows)[:,1:]
            base=groups('recency')
            for a,x in stats.items():
                v=groups(a)
                assert np.array_equal(v[:,0],base[:,0]) and sum(v[:,0])==1122
                np.testing.assert_allclose(sum(v[:,1])/1122,x[metric]['mean'],atol=1e-12)
                if a=='recency':continue
                d=v[:,1]-base[:,1]
                np.testing.assert_allclose(sum(d)/1122,x[metric]['diff'],atol=1e-12)
                draws=d[idx].sum(1)/v[:,0][idx].sum(1)
                np.testing.assert_allclose(np.percentile(draws,[2.5,97.5]),x[metric]['ci95'],atol=1e-12)
        print('Five reader arms checked, including paired intervals')
if __name__=='__main__':run()
