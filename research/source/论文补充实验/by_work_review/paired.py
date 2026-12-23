"""Run from project root. Re-score only fixed development predictions."""
import sys,json,hashlib,csv
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from sacrebleu.metrics import CHRF,TER,BLEU
O=Path(__file__).resolve().parent
sys.path.insert(0,str(O.parent))
from transfer_analysis import d,read,jl,inc,matched,norm
from gloss_scores import ter_stats
def save(file,records):
    with (O/file).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
def text(s):return ' '.join(s.split())
def ter(path,pairs,pool):
    cache='ter_'+hashlib.sha256(path.read_bytes()).hexdigest()[:16]+'.json'
    for loc in (path.parent/cache,O/cache):
        if loc.is_file():return np.asarray(read(loc))
    v=list(pool.map(ter_stats,pairs,chunksize=1));(O/cache).write_text(json.dumps(v));return np.array(v)
def main():
    p=jl(inc/'passages_300.jsonl');ids=[x['sample_id'] for x in p];refs=[text(x['output']) for x in p]
    groups=[x['group_id'] for x in p]
    spans=read(d/'term_spans.json')
    by={sid:[h for h in spans if h['sample_id']==sid and h['prompted']] for sid in ids}
    idx=[i for i,sid in enumerate(ids) if by[sid]]
    assert len(idx)==225 and sum(map(len,by.values()))==606
    arms=['base','00','10','30','50','70','100','baseG','10G']
    paths={}
    for k in arms:
        name=k.rstrip('G')
        key='base' if name=='base' else 'passage_'+name
        root=d/'runs'
        paths[k]=(root/'glossary'/key if k.endswith('G') else root/'main'/key/'batch_eval')/'predictions.jsonl'
    pairs=[('early','50','100',list(range(300))),('gloss_base','baseG','base',idx),('gloss_10','10G','10',idx)]
    for seed in ('20261216','20261217'):
        path=O.parent.parent/'.tcm_paper_work/review_v2'/('early_'+seed)/'passage_100/batch_eval/predictions.jsonl'
        if path.exists():
            paths[seed+'100']=path;paths[seed+'50']=d/'runs'/('order_'+seed)/'passage_50/batch_eval/predictions.jsonl'
            pairs.append(('early'+seed,seed+'50',seed+'100',list(range(300))))
    metrics={'chrF++':CHRF(word_order=2),'BLEU':BLEU(tokenize='13a'),'TER':TER()}
    tables={};caps={};flags={};ratios={}
    with ProcessPoolExecutor(max_workers=5) as pool:
        for name,path in paths.items():
            rows={x['sample_id']:x for x in jl(path) if x['material_type']=='classical_passage'}
            assert set(rows)==set(ids) and all(rows[x['sample_id']]['reference']==x['output'] for x in p)
            data=[rows[i] for i in ids];hyps=[text(x['prediction']) for x in data]
            caps[name]=np.array([int(x['hit_length_limit']) for x in data])
            flags[name]=np.array([int(x['repeat']['severe_repetition_risk']) for x in data])
            ratios[name]=np.array([len(h.split())/max(1,len(r.split())) for h,r in zip(hyps,refs)])
            tables[name]={k:np.array(m._extract_corpus_statistics(hyps,[refs])) for k,m in metrics.items() if k!='TER'}
            tables[name]['TER']=ter(path,list(zip(hyps,refs)),pool)
            tables[name]['hits_pp']=np.array([[sum(matched(h,norm(s)) for h in by[i]),len(by[i])] for i,s in zip(ids,hyps)])
            if not name.endswith('G'):
                old=read(path.parent/'scores.json')['classical_passage']
                for k,m in metrics.items():
                    assert abs(m._compute_score_from_stats(tables[name][k].sum(axis=0).tolist()).score-old[k]['score'])<1e-6,(name,k)
            print(name,'checked',flush=True)
    out=[]
    for label,a,b,sel in pairs:
        blocks=list(dict.fromkeys(groups[i] for i in sel))
        clusters=[[i for i in sel if groups[i]==g] for g in blocks]
        draws=np.random.default_rng(20261207).integers(0,len(blocks),size=(3000,len(blocks)))
        for metric in list(metrics)+(['hits_pp'] if label.startswith('gloss') else []):
            score=lambda x:100*x[0]/x[1] if metric=='hits_pp' else metrics[metric]._compute_score_from_stats(x.tolist()).score
            pt={};bs={}
            for model in (a,b):
                agg=np.array([tables[model][metric][ix].sum(axis=0) for ix in clusters])
                pt[model]=score(agg.sum(axis=0))
                bs[model]=np.array([score(x) for x in agg[draws].sum(axis=1)])
            low,high=np.quantile(bs[a]-bs[b],[.025,.975])
            out.append(dict(comparison=label,a=a,b=b,n=len(sel),groups=len(blocks),metric=metric,score_a=pt[a],score_b=pt[b],difference=pt[a]-pt[b],low=low,high=high))
            print(label,metric,round(pt[a]-pt[b],3),round(low,3),round(high,3),flush=True)
    save('paired_validation.csv',out)
    stable=~np.any([caps[k]|flags[k] for k in arms[:7]],axis=0).astype(bool)
    results=[]
    for k in arms[:7]:
        ts=tables[k]['TER']
        total=ts.sum(axis=0)
        results.append(dict(model=k,n=len(ids),cap=int(caps[k].sum()),severe=int(flags[k].sum()),both=int((caps[k]&flags[k]).sum()),median_length_ratio=np.median(ratios[k]),gt3x=int((ratios[k]>3).sum()),ter_full=100*total[0]/total[1],pct_edits_on_caps=100*ts[caps[k]==1,0].sum()/total[0],common_n=int(stable.sum()),ter_common=metrics['TER']._compute_score_from_stats(ts[stable].sum(axis=0).tolist()).score))
    save('repetition_sensitivity.csv',results)
if __name__=='__main__':main()

