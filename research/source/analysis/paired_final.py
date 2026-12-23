"""Run with the project root as cwd, SacreBLEU 2.6.0, numpy. No network access."""
from pathlib import Path
import sys,json,csv,hashlib,os,statistics
import numpy as np
from sacrebleu.metrics import CHRF, BLEU,TER
from calc_ter import clean,key,read
sys.path[:0]=['论文补充实验','fullft_cloud/incoming']
from transfer_analysis import matched,norm
from v6_training_helpers import repeat_detail
w=Path('.tcm_paper_work/review_v2')
art=Path(__file__).parent
d=Path('论文补充实验/CompShare_20261215')
panel=read(Path('fullft_cloud/incoming/passages_300.jsonl'))
ids=[r['sample_id'] for r in panel]
ref=[clean(r['output']) for r in panel]
g=np.array([r['group_id'] for r in panel])
sp=json.loads((d/'term_spans.json').read_bytes())
by={s:[x for x in sp if x['sample_id']==s] for s in ids}
pr={s:[x for x in by[s] if x['prompted']] for s in ids}
idx=np.array([i for i,k in enumerate(ids) if pr[k]])
assert (len(ids),len(set(g)),len(sp),sum(map(len,pr.values())),len(idx))==(300,129,644,606,225)
ch=CHRF(word_order=2)
def save(name,rows):
 with (art/name).open('w',encoding='utf-8-sig',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
def info(path):return json.loads(path.read_bytes())
def extract(path,indices,mode=False):
 data={x['sample_id']:x for x in read(path) if x['sample_id'] in by}
 assert all(ids[i] in data for i in indices)
 rows=[data[ids[i]] for i in indices]
 hyps=[clean(x['prediction']) for x in rows]
 refs=[ref[i] for i in indices]
 if not mode:assert [clean(x['reference']) for x in rows]==refs
 cap=np.array([x['hit_length_limit'] for x in rows],bool)
 severe=np.array([repeat_detail(x['prediction'])['severe_repetition_risk'] for x in rows],bool)
 pairs=pr if mode else by
 hits=np.array([[sum(matched(x,norm(h)) for x in pairs[ids[i]]),len(pairs[ids[i]])] for h,i in zip(hyps,indices)])
 vals=dict(chrf=np.array(ch._extract_corpus_statistics(hyps,[refs])),match=hits)
 if mode:
  vals['ter']=np.array([ter[key(pair)] for pair in zip(hyps,refs)])
 return vals,cap,severe
def estimate(x,k):
 if k=='match' or k=='ter':return 100*x[0]/x[1]
 return ch._compute_score_from_stats(x.tolist()).score
def value(x,k,sel):return estimate(x[k][sel].sum(0),k)
def compare(label,a,b,groups,sel,metrics):
 _,ix=np.unique(groups[sel],return_inverse=True)
 n=ix.max()+1
 draws=np.random.default_rng(20261207).integers(0,n,(3000,n))
 weights=np.array([np.bincount(row,minlength=n) for row in draws],dtype=float)
 for k in metrics:
  def boot(tab):
   v=tab[k][sel];agg=np.zeros((n,v.shape[1]))
   np.add.at(agg,ix,v)
   return np.array([estimate(x,k) for x in weights@agg])
  diff=boot(a)-boot(b)
  x=value(a,k,sel);y=value(b,k,sel)
  l,h=np.quantile(diff,[.025,.975])
  comparisons.append(dict(pair=label,n=len(sel),groups=n,metric=k,A=x,B=y,delta=x-y,low=l,high=h))
comparisons=[]
allrows=np.arange(300)
if sys.argv[1]=='full':
 rows=[];folds=[]
 base,bc,bs=extract(d/'runs/main/base/batch_eval/predictions.jsonl',allrows)
 for seed in [20261117,20261216,20261217]:
  scores={}
  for arm in ['w0','w10','w50','w100','budget']:
   p=w/f's{seed}_{arm}'
   validation=info(p/'verified.json')['validation']; raw=validation['classical_passage']
   tab,c,s=extract(p/'batch_eval/predictions.jsonl',allrows)
   assert abs(value(tab,'chrf',allrows)-raw['chrF++']['score'])<1e-6
   assert c.sum()==raw['caps'] and s.sum()==raw['severe_repetition_risks']
   scores[arm]=(tab,c,s)
   rows.append(dict(seed=seed,arm=arm,passage=value(tab,'chrf',allrows),bleu=raw['BLEU']['score'],ter=raw['TER']['score'],term=validation['term']['chrF++']['score'],match=value(tab,'match',allrows),caps=c.sum(),severe=s.sum()))
  for arm in ['w100','budget','w10','w0']:
   a,ac,ar=scores['w50'];b,cc,cr=scores[arm]
   compare(f'{seed}_w50-{arm}',a,b,g,allrows,['chrf','match'])
   subset=np.where(~(ac|ar|cc|cr))[0]
   compare(f'{seed}_clean_w50-{arm}',a,b,g,subset,['chrf'])
  if seed==20261117:
   for book in ['bencao','neijing','shanghan','nanjing']:
    p=w/f's20261117_exclude_{book}';v=info(p/'verified.json')
    sub=np.array([i for i,row in enumerate(panel) if row['source_collection'].split('_')[0]==book])
    b,c,s=extract(p/'batch_eval/predictions.jsonl',allrows)
    a,ac,ar=scores['w50']
    assert abs(value(b,'chrf',sub)-v['excluded_scores']['classical_passage']['chrF++']['score'])<1e-6
    compare(book+'_omit-full',b,a,g,sub,['chrf'])
    compare(book+'_omit-base',b,base,g,sub,['chrf'])
    sub2=np.intersect1d(sub,np.where(~(c|s|ac|ar|bc|bs))[0])
    for label,sel in [('all',sub),('clean',sub2)]:
     folds.append(dict(work=book,subset=label,n=len(sel),groups=len(set(g[sel])),training=info(p/'plan.json')['counts']['classical_passage'],base=value(base,'chrf',sel),full=value(a,'chrf',sel),omitted=value(b,'chrf',sel),caps=c[sel].sum(),severe=s[sel].sum()))
 save('full_scores.csv',rows);save('work_holdout.csv',folds);save('full_intervals.csv',comparisons)
else:
 ter=dict(read(art/'ter_stats.jsonl'))
 out=[];signature=None
 for model in ['base','passage_10']:
  folder=w/'singleton'/model;data={};hashes={}
  for cond in ['A','repeat','original','strict','flexible','original_placebo','strict_placebo','flexible_placebo']:
   path=folder/(cond+'.jsonl')
   rec={x['sample_id']:x for x in read(path)}
   assert set(rec)==set(ids if cond in ('A','repeat') else [ids[i] for i in idx])
   hashes[cond]={i:(x['prompt_digest'],x['prompt_length']) for i,x in rec.items()}
   if cond=='A':first=rec
   if cond=='repeat':
    assert rec==first
    continue
   if cond.endswith('_placebo'):
    assert all(hashes[cond][k][1]==hashes[cond[:-8]][k][1] and hashes[cond][k][0]!=hashes[cond[:-8]][k][0] for k in rec)
   data[cond]=extract(path,idx,True)
  assert signature is None or signature==hashes
  signature=hashes
  stable=np.where(~np.any([c|s for a,c,s in data.values()],axis=0))[0]
  for label,sel in [('all',np.arange(len(idx))),('clean',stable)]:
   for cond,(tab,c,s) in data.items():
    out.append(dict(model=model,condition=cond,subset=label,n=len(sel),hits=tab['match'][sel,0].sum(),pairs=tab['match'][sel,1].sum(),match=value(tab,'match',sel),chrf=value(tab,'chrf',sel),ter=value(tab,'ter',sel),caps=c[sel].sum(),severe=s[sel].sum()))
    if cond not in ('original','strict','flexible'):continue
    for comp in ['A',cond+'_placebo']:
     compare(f'{model}_{label}_{cond}-{comp}',tab,data[comp][0],g[idx],sel,['match','chrf','ter'])
 save('prompts.csv',out);save('prompt_intervals.csv',comparisons)
print('verified',len(comparisons))