"""Recompute paired differences and confidence intervals from numerical group totals."""
from pathlib import Path
import csv,json,sys,gzip
import numpy as np
from sacrebleu.metrics import CHRF
ch=CHRF(word_order=2)
def estimate(x,k):
 if k in ['match','ter']:return 100*x[0]/x[1]
 return ch._compute_score_from_stats(x.tolist()).score
root=Path(__file__).resolve().parent
num=0
for family in ['full','prompt']:
 with gzip.open(root/(family+'_groups.json.gz'),'rt',encoding='utf8') as f:
  groups=json.load(f)
 with (root/(family+'_intervals.csv')).open(encoding='utf-8-sig') as f:
  rows=list(csv.DictReader(f))
 assert len(rows)==len(groups)
 for r in rows:
  key=r['pair']+'/'+r['metric']
  a,b=[np.asarray(x,dtype=float) for x in groups[key]]
  n=int(r['groups'])
  assert a.shape==b.shape and len(a)==n
  draws=np.random.default_rng(20261207).integers(0,n,(3000,n))
  W=np.array([np.bincount(x,minlength=n) for x in draws],dtype=float)
  f=lambda x: estimate(x,r['metric'])
  scores=lambda tab:np.array([f(x) for x in W@tab])
  lo,hi=np.quantile(scores(a)-scores(b),[.025,.975])
  x,y=f(a.sum(axis=0)),f(b.sum(axis=0))
  np.testing.assert_allclose([x,y,x-y,lo,hi],[float(r[k]) for k in ['A','B','delta','low','high']],rtol=0,atol=1e-8,err_msg=key)
  num+=1
print('Verified',num,'paired intervals from numeric group totals.')
