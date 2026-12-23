"""Dictionary agreement on fixed validation data. Never reads the test set."""
from pathlib import Path
import json,csv,re,unicodedata,hashlib,collections,sys
import numpy as np
from functools import lru_cache

d=Path(__file__).resolve().parent/'CompShare_20261215'
inc=d.parents[1]/'fullft_cloud/incoming'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def jl(p):return [json.loads(l) for l in p.read_text(encoding='utf8').splitlines()]
def check(p,key):assert hashlib.sha256(p.read_bytes()).hexdigest()==read(d/'glossary_freeze.json')[key]
def norm(text):
    s=unicodedata.normalize('NFKD',text.casefold())
    return ' '+' '.join(re.findall(r'[a-z0-9]+',''.join(c for c in s if not unicodedata.combining(c))))+' '

@lru_cache(None)
def forms(v):
    xs={v}
    if '(s)' in v:xs={v.replace('(s)',''),v.replace('(s)','s')}
    return {norm(x) for x in xs if norm(x).strip()}

def matched(h,text):
    return int(any(f in text for v in h['variants'] for f in forms(v)))

def interval(groups,change):
    # Paired cluster bootstrap of the pooled rate, using identical denominators.
    _,idx=np.unique(groups,return_inverse=True)
    n=np.bincount(idx)
    diff=np.bincount(idx,weights=change)
    if len(n)<2:return None
    draws=np.random.default_rng(20261215).integers(0,len(n),size=(3000,len(n)))
    return np.round(100*np.quantile(diff[draws].sum(1)/n[draws].sum(1),[.025,.975]),3).tolist()

def write_csv(name,rows):
    with (d/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)

def main():
    check(d/'term_spans.json','spans_sha256')
    check(d/'glossary.json','glossary_sha256')
    check(inc/'passages_300.jsonl','panel_sha256')
    panel={x['sample_id']:x for x in jl(inc/'passages_300.jsonl')}
    spans=read(d/'term_spans.json')
    gloss=read(d/'glossary.json')
    assert len({(x['sample_id'],x['group']) for x in spans})==len(spans)
    arms={'base':'base',**{str(k):f'passage_{k:02}' for k in (0,10,30,50,70,100)}}
    paths={k:d/'runs/main'/v/'batch_eval' for k,v in arms.items()}
    paths.update({k+'G':d/'runs/glossary'/arms[k] for k in ('base','10')})
    predictions={}
    caps={}
    for k,p in paths.items():
        if not (p/'predictions.jsonl').exists():continue
        rows=[x for x in jl(p/'predictions.jsonl') if x['material_type']=='classical_passage']
        assert len(rows)==300 and {x['sample_id'] for x in rows}==set(panel)
        assert all(x['reference']==panel[x['sample_id']]['output'] for x in rows)
        predictions[k]={x['sample_id']:x['prediction'] for x in rows}
        caps[k]={x['sample_id'] for x in rows if x['hit_length_limit']}
    if '--final' in sys.argv: assert set(predictions)==set(paths)
    normalized={k:{i:norm(v) for i,v in vals.items()} for k,vals in predictions.items()}
    # Predefined exploratory candidates, not adjudicated senses.
    context=set('太阳 少阳 阳明 太阴 少阴 厥阴 伤寒 气味 寒热 五味 心下 下之'.split())
    table=[]
    for h in spans:
        sid=h['sample_id']
        ref=panel[sid]['output']
        table.append(dict(**h,context_candidate=h['zh'] in context,reference_hit=matched(h,norm(ref)),
            **{k:matched(h,s[sid]) for k,s in normalized.items()}))
    write_csv('term_pair_audit.csv',table)
    groups={'all':table,'seen':[h for h in table if h['seen']],'unseen':[h for h in table if not h['seen']],
        'exact_seen':[h for h in table if h['exact']], 'multi_variant':[h for h in table if h['multiple']],
        'context_candidates':[h for h in table if h['context_candidate']],
        'prompted':[h for h in table if h['prompted']],
        'reference_supported':[h for h in table if h['reference_hit']],
        'exclude_headings':[h for h in table if h['zh'] not in ('主治','气味','验方','修治')]}
    for t in (0,1):
        for p in (0,1):
            groups[f'term{t}_passage{p}']=[h for h in table if h['seen']==t and h['in_passage']==p]
    for k,rows in [('context_candidates',groups['context_candidates'])]:
        write_csv(k+'.csv',[dict(sid=h['sample_id'],term=h['zh'],source=panel[h['sample_id']]['input'],
            reference=panel[h['sample_id']]['output'],**{name:pr[h['sample_id']] for name,pr in predictions.items()}) for h in rows])
    rates=[];comparisons=[]
    contrasts={'10-base':{'10':1,'base':-1},'50-10':{'50':1,'10':-1},'10-100':{'10':1,'100':-1},
        '0-base':{'0':1,'base':-1},'50-100':{'50':1,'100':-1},
        'baseG-base':{'baseG':1,'base':-1},'10G-10':{'10G':1,'10':-1},
        'interaction':{'10G':1,'10':-1,'baseG':-1,'base':1}}
    for label,items in groups.items():
        if not items:continue
        clusters=[h['cluster'] for h in items]
        common=dict(subset=label,pairs=len(items),passages=len({h['sample_id'] for h in items}),
                    concepts=len({h['group'] for h in items}),clusters=len(set(clusters)))
        for k in predictions:
            hits=sum(h[k] for h in items)
            rates.append(dict(**common,model=k,hits=hits,percent=round(100*hits/len(items),3)))
        for name,coefs in contrasts.items():
            if not set(coefs)<=predictions.keys():continue
            delta=[sum(h[k]*v for k,v in coefs.items()) for h in items]
            limits=interval(clusters,delta)
            comparisons.append(dict(**common,contrast=name,delta_pp=round(100*np.mean(delta),3),
                low=limits[0] if limits else None,high=limits[1] if limits else None))
    write_csv('term_rates.csv',rates)
    write_csv('term_contrasts.csv',comparisons)
    write_csv('term_controls.csv',[dict(model=k,cap_count=len(caps[k]),
        unsupported_matches=sum(not h['reference_hit'] and h[k] for h in table),
        no_gloss_changes=sum(not gloss[i] and predictions[k][i]!=predictions[k[:-1]][i] for i in panel) if k.endswith('G') else '')
        for k in predictions])
    print('missing',sorted(set(paths)-set(predictions)))
    for r in rates:
        if r['subset'] in ('all','seen','unseen'):print(r['subset'],r['model'],r['hits'],r['pairs'],r['percent'])

if __name__=='__main__':
    assert interval(['a','b','b'],[0,0,0])==[0.,0.]
    assert interval(['a','b'],[1,1])==[100.,100.]
    assert matched({'variants':['qi']},norm('qian'))==0 and matched({'variants':['Qi']},norm('qi.'))==1
    main()
