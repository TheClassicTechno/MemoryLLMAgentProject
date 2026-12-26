"""Build two private blinded sheets from recovered original paired predictions."""
import csv, json, random, re, sys
from pathlib import Path
folder=Path(__file__).resolve().parent
norm=lambda s: re.findall(r'\w+',str(s).casefold())
def build(source,dest):
    saved=json.loads((folder.parent/'extensions_dec20/transfer.json').read_text())
    rows=[json.loads(line) for line in source.read_text().splitlines()]
    if len(saved)!=86 or len(rows)!=86 or sorted(r['i'] for r in rows)!=list(range(86)):
        raise ValueError('Need all 86 unique, zero-indexed cases in transfer.py order')
    unique={}
    for r in sorted(rows,key=lambda x:x['i']):
        for arm in ('50','100'):
            answer=r['answer'+arm]
            if int(norm(answer)==norm(r['gold']))!=saved[r['i']]['exact'+arm]:
                raise ValueError(f"Exact-match replay failed at {r['i']} arm {arm}")
            unique.setdefault((r['question'],r['gold'],answer),[]).append([r['i'],arm])
    keys=list(unique)
    random.Random(42).shuffle(keys)
    dest.mkdir(parents=True,exist_ok=False)
    mapping={f'C{i:03}':unique[key] for i,key in enumerate(keys,1)}
    (dest/'private_key.json').write_text(json.dumps(mapping,indent=2))
    for name in ('nick','juli'):
        with (dest/(name+'.csv')).open('x',newline='') as out:
            writer=csv.writer(out)
            writer.writerow(['item','question','reference','answer','label','comment'])
            for item,key in zip(mapping,keys):
                writer.writerow([item,*key,'',''])
if __name__=='__main__':
    build(Path(sys.argv[1]),Path(sys.argv[2]))
