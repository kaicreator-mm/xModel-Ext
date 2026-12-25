import unittest
from collections import Counter
from plan import *
from train import rate
class Checks(unittest.TestCase):
 def test_draws(self):
  a,b=[[dict(id=k+d+str(i),direction=d) for d in DIRS for i in range(37)] for k in 'ab']
  x,y,z=[schedule(a,3200,b,m) for m in ([50,50],[20,80],[70,70])]
  self.assertEqual(Counter(sum_flat(x)),Counter(sum_flat(y)))
  self.assertNotEqual(x,y)
  for batches,n in ((x,12800),(y,12800),(z,17920)):
   for d in DIRS:
    self.assertEqual(sum(i.startswith('b'+d) for i in sum_flat(batches)),n)
    self.assertTrue(all(sum(i[1:].startswith(d) for i in batch)==8 for batch in batches))
 def test_lr(self):
  self.assertAlmostEqual(rate(4799,4800,.05,5e-5),5e-6)
  self.assertAlmostEqual(rate(159,3200,.05,5e-5),5e-5)
 def test_blocked(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);save(p/'admission.json',dict(training_admitted=False))
   with self.assertRaises(ValueError):admitted(p)
 def test_mobile(self):
  r=lines(ROOT/'mobile-dev.jsonl')
  self.assertEqual(len({x['semantic_family'] for x in r}),1000)
  self.assertEqual(Counter(i['direction'] for i in r),{d:500 for d in DIRS})
def sum_flat(x):return [i for batch in x for i in batch]
if __name__=='__main__':unittest.main()
