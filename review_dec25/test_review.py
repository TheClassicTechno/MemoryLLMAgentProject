import unittest
import json
from pathlib import Path
import numpy as np
from chronology import measure

folder=Path(__file__).parent
def read(name):
    return json.loads((folder/(name+'.json')).read_text())

class Audit(unittest.TestCase):
    def test_beyond_cap(self):
        r=measure(np.arange(6),set(range(6)))
        self.assertEqual((r['full_retained'],r['full_exposable'],r['full_dense']),(1,0,0))
        self.assertAlmostEqual(r['full_dense_turn'],5/6)

    def test_truncated_label_stays_required(self):
        r=measure(np.array([1,2]),{1,2})
        self.assertEqual((r['full_retained'],r['full_dense_turn']),(0,.5))

    def test_fifo_eviction(self):
        r=measure(-np.arange(51),{0})
        self.assertEqual((r['full_dense'],r['fifo_retained']),(1,0))

    def test_tie(self):
        self.assertEqual(measure(np.zeros(6),{0})['fifo_dense'],0)

    def test_ci_and_ranges(self):
        d=read('chronology')
        self.assertEqual(d['disjoint_available']['n'],65)
        self.assertLess(d['available_ranges']['fifo_dense'][0],0)
        for r in d.values():
            if 'counts' in r:
                for store in ['full','fifo']:
                    c=r['counts']
                    self.assertLessEqual(c[store+'_dense'],c[store+'_exposable'])
                    self.assertLessEqual(c[store+'_exposable'],c[store+'_retained'])

    def test_task4(self):
        d=read('reader')
        self.assertEqual(sum(r['all']['n'] for r in d['conditions'].values()),6732)
        for m in d['contrasts'].values():
            j=m['judge']
            self.assertGreater(j['all_row_bounds'][0],0)
            self.assertLessEqual(j['all_row_bounds'][1]-j['all_row_bounds'][0],(1122-j['n'])/1122+1e-10)

    def test_reservoir(self):
        r=read('retention')['locomo']
        self.assertEqual(r['n'],1122)
        self.assertAlmostEqual(r['gap'],r['oracle']-r['reservoir'])
        self.assertGreater(r['transfer']['retention'],r['reservoir'])

class Packet(unittest.TestCase):
    def test_mock_only(self):
        import tempfile, csv
        from convomem_packet import build
        with tempfile.TemporaryDirectory() as d:
            source=Path(d)/'mock.jsonl'
            dest=Path(d)/'packet'
            rows=json.loads((folder.parent/'extensions_dec20/transfer.json').read_text())
            source.write_text('\n'.join(json.dumps(dict(i=i,question=str(i),gold='a',
               answer50='a' if r['exact50'] else 'b',answer100='a' if r['exact100'] else 'c'))
               for i,r in enumerate(rows)))
            build(source,dest)
            mapping=json.loads((dest/'private_key.json').read_text())
            self.assertEqual(sum(map(len,mapping.values())),172)
            self.assertEqual((dest/'nick.csv').read_bytes(),(dest/'juli.csv').read_bytes())
            with (dest/'nick.csv').open() as f:
                self.assertEqual(next(csv.reader(f)),['item','question','reference','answer','label','comment'])
