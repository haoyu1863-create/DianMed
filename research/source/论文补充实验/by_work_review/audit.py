"""Run from project root with the project's SacreBLEU 2.6.0 environment. No reference texts are exported."""
import sys,csv,json,hashlib,re,os
from pathlib import Path
import numpy as np
from collections import Counter
import sacrebleu
R=Path.cwd()
O=Path(__file__).resolve().parent
sys.path[:0]=[str(R/'.tcm_paper_work'),str(R/'论文补充实验')]
import review_score as sc
import transfer_analysis as ta
b=sc.bench
d=ta.d
def save(name,obj):
    (O/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')
def csvsave(name,rows):
    with (O/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def glossary():
    ta.check(d/'term_spans.json','spans_sha256')
    ta.check(d/'glossary.json','glossary_sha256')
    ta.check(ta.inc/'passages_300.jsonl','panel_sha256')
    spans=ta.read(d/'term_spans.json')
    panel={x['sample_id']:x for x in ta.jl(ta.inc/'passages_300.jsonl')}
    assert len(panel)==300 and len(spans)==644 and sum(h['prompted'] for h in spans)==606
    old=list(csv.DictReader((d/'term_pair_audit.csv').open(encoding='utf-8-sig')))
    assert len(old)==len(spans)
    p={'reference_hit':{k:v['output'] for k,v in panel.items()}}
    for k in ('base','0','10','30','50','70','100','baseG','10G'):
        name=k.rstrip('G')
        arm=name if name=='base' else 'passage_'+name.zfill(2)
        path=(d/'runs/glossary'/arm if k.endswith('G') else d/'runs/main'/arm/'batch_eval')
        rows=[x for x in ta.jl(path/'predictions.jsonl') if x['material_type']=='classical_passage']
        assert len(rows)==300 and all(x['reference']==panel[x['sample_id']]['output'] for x in rows)
        p[k]={x['sample_id']:x['prediction'] for x in rows}
    stats={k:[0,0] for k in p};cases=[]
    for h,prev in zip(spans,old,strict=True):
        key=h['sample_id']
        assert (key,h['group'])==(prev['sample_id'],prev['group'])
        for k,items in p.items():
            z=ta.norm(items[key])
            found=ta.matched(h,z)
            words=z.split()
            variants=[f.split() for v in h['variants'] for f in ta.forms(v)]
            assert int(any(words[i:i+len(f)]==f for f in variants for i in range(len(words))))==found==int(prev[k])
            stats[k][0]+=found
            if h['prompted']:stats[k][1]+=found
        if h['zh']=='常色':
            sentences=re.split(r'(?<=[.!?])\s+',p['10G'][key])
            assert h['variants']==['Normal complexion']
            cases.append(dict(sample=key,listed=h['variants'],singular=ta.matched(h,ta.norm('normal complexion')),plural=ta.matched(h,ta.norm('normal complexions')),hits=[s for s in sentences if ta.matched(h,ta.norm(s))],plural_nonhits=[s for s in sentences if 'normal complexions' in s]))
    assert len(cases)==2 and stats['10G'][1]==469 and stats['baseG'][1]==582
    res={'counts_644_606':stats,'case':cases,'comparisons':len(spans)*len(p),'discrepancies':0}
    print(res,flush=True);save('glossary_audit.json',res)
def main():
    assert sacrebleu.__version__=='2.6.0'
    glossary()
    rows=b.get_rows(b.read_cohort(b.HERE/'test_chat'))
    preds={}
    manifests={}
    for m in sc.CHECKPOINTS:
        f=R/'.tcm_paper_work/revision/batched/test132'/m/'predictions.jsonl'
        manifests[m]=hashlib.sha256(f.read_bytes()).hexdigest()
        z=b.read_lines(f);b.check_predictions(z,rows)
        preds[m]=b.unique_rows(z,'id')
    ids=[i for i,r in rows.items() if r['material_type']=='classical_passage']
    assert len(ids)==100
    labels=[rows[q]['source_collection'] for q in ids]
    groups=[rows[q]['group_id'] for q in ids]
    assert len(set(groups))==79 and len(set(zip(groups,labels)))==79
    prev=ta.read(R/'论文补充实验/补充实验_汇总指标.json')['matched_132']['classical_passage']
    train=b.dataset_rows(b.DEFAULT_DATASET,'train')[0]
    counts=Counter(x['source_collection'] for x in train if x['material_type']=='classical_passage')
    B=[k for k in b.PASSAGES if k.startswith('bencao_')]
    H=['neijing_suwen','neijing_lingshu']
    panels={k:[k] for k in b.PASSAGES}
    panels.update(All=list(b.PASSAGES),Bencao=B,Neijing=H,Other=H+['nanjing','shanghan'])
    print('Extracting segment statistics',flush=True)
    stats=sc.per_segment_stats(rows,preds,ids)
    result=[];cache={}
    def record(name,metric,models,boots,n,g,tr):
        row=dict(panel=name,metric=metric,items=n,groups=g,training_passages=tr)
        for m in sc.CHECKPOINTS:
            row[m]=models[m]
            row[m+'_lo'],row[m+'_hi']=np.quantile(boots[m],[.025,.975])
        row['delta']=models['focused']-models['base']
        row['lo'],row['hi']=np.quantile(boots['focused']-boots['base'],[.025,.975])
        result.append(row)
        if metric=='chrF++':print(name,n,g,tr,*(round(row[k],3) for k in ['base','focused','delta','lo','hi']),flush=True)
    for name,src in panels.items():
        idx=[i for i,k in enumerate(labels) if k in src]
        gg=list(dict.fromkeys(groups[i] for i in idx))
        clusters=[[i for i in idx if groups[i]==g] for g in gg]
        # Use same first-occurrence group order and seed as the original grouped benchmark.
        draw=np.random.default_rng(sc.SEED).integers(0,len(gg),size=(3000,len(gg)))
        for label,(obj,vals) in stats.items():
            pt={};bt={}
            for model,mat in vals.items():
                agg=np.array([mat[ix].sum(axis=0) for ix in clusters])
                score=lambda x:obj._compute_score_from_stats(x.tolist()).score
                pt[model]=score(agg.sum(axis=0))
                bt[model]=np.array([score(x) for x in agg[draw].sum(axis=1)])
                if name=='All' or name in b.PASSAGES:
                    archived=prev['scores'] if name=='All' else prev['strata'][name]
                    assert abs(pt[model]-archived[model][label])<1e-7
                cache[name,label,model]=(pt[model],agg)
            record(name,label,pt,bt,len(idx),len(gg),sum(counts[k] for k in src))
    for macro,keys in [('Macro4',['Bencao','Neijing','nanjing','shanghan']),('Macro5',['Bencao',*H,'nanjing','shanghan']),('Macro10',list(b.PASSAGES))]:
        gen=np.random.default_rng(sc.SEED);draws={}
        for k in keys:
            g=len(cache[k,'BLEU','base'][1]); draws[k]=gen.integers(0,g,size=(3000,g))
        for label,(obj,_) in stats.items():
            pt={};bt={}
            for model in preds:
                pt[model]=np.mean([cache[k,label,model][0] for k in keys])
                bt[model]=np.mean([[obj._compute_score_from_stats(x.tolist()).score for x in cache[k,label,model][1][draws[k]].sum(axis=1)] for k in keys],axis=0)
            record(macro,label,pt,bt,100,79,sum(counts.values()))
    csvsave('score_by_work.csv',result)
    save('verification.json',dict(prediction_sha256=manifests,seed=sc.SEED,draws=3000,version=sacrebleu.__version__,training_counts=counts,score_checks=99))
if __name__=='__main__':main()

