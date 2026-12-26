"""Separate admission and ranking draws in the three published random/random cells."""
import json,random,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'neurips_experiments'))
import study as s
import squad_stream_study as squad

def score(streams,seed):
    admission=random.Random(seed)
    ranking=random.Random(seed+1)
    hits=held=n=0
    for items,targets in streams:
        buf=s.retain('random',items,5,admission)
        for target in targets:
            chosen=s.select('random',buf,'',3,target,ranking)
            n+=1
            held+=any(t.fact_id==target for t in buf)
            hits+=any(t.fact_id==target for t in chosen)
    assert hits<=held<=n
    return dict(hits=hits,held=held,n=n,recall=hits/n)

def run(public=False):
    episodes=s.generate_episode_set(s.N_EPISODES,s.SEED,distractor_density=s.DISTRACTOR_DENSITY)
    synthetic=[(e.facts,[q.required_fact_id for q in e.questions]) for e in episodes]
    positions=json.loads((root/'review_dec25/squad_positions.json').read_text())
    if public:
        # The two random policies use only stream order and target index.
        facts=[squad.SFact(i, '', i, '') for i in range(squad.NUM_FACTS)]
        natural=[(facts,[i]) for i in positions]
    else:
        natural=[(e['facts'],[e['required_fact_id']]) for e in squad.build_episodes(random.Random(squad.SEED))]
        assert [targets[0] for _,targets in natural]==positions
    out={}
    for name,streams in [('synthetic',synthetic),('squad',natural)]:
        runs=[score(streams,s.SEED+2*i) for i in range(50)]
        x=[r['recall'] for r in runs]
        out[name]=dict(primary=runs[0],mean=sum(x)/len(x),low=min(x),high=max(x),runs=runs)
    return out

if __name__=='__main__':
    print(json.dumps(run(),indent=2))
