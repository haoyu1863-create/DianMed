"""Weighted masked CE and validation-only selection; no model loading on import."""
import hashlib,random,math,re
from collections import defaultdict,Counter
import v6_utils as u

def row_seed(seed,sample_id):
    return int(hashlib.sha256(f'{seed}|{sample_id}'.encode()).hexdigest()[:8],16)%(2**31)

def encode(tok,row):
    from task_balance_helpers import end_supervision_at_eos
    e=u.encode_row(tok,row,row['sample_id'])
    original=e['ids']
    e['ids']=end_supervision_at_eos(original,e['prompt_length'],tok.eos_token_id,(120026,))
    assert original[:len(e['ids'])]==e['ids'] and e['ids'][-1]==tok.eos_token_id
    e['target_tokens']=len(e['ids'])-e['prompt_length']
    e['material_type']=row['material_type'];e['source_collection']=row['source_collection']
    assert 0<e['prompt_length']<len(e['ids'])<=8192
    return e

def select_monitor(rows,encoded,seed):
    rng=random.Random(seed);length={e['sample_id']:e['target_tokens'] for e in encoded}
    grouped=defaultdict(list);terms=defaultdict(list);chosen=[]
    for r in rows:
        (terms[r['standard']] if r['material_type']=='term' else grouped[r['source_collection']]).append(r)
    for key,rs in sorted(grouped.items()):
        rs=sorted(rs,key=lambda r:(length[r['sample_id']],r['sample_id']))
        # Fixed shorter/longer strata for every classical source; no model outputs consulted.
        halves=[rs[:max(1,len(rs)//2)],rs[max(1,len(rs)//2):]]
        for half in halves:
            if half:chosen.append(rng.choice(half))
    for key,rs in sorted(terms.items()):chosen+=rng.sample(sorted(rs,key=lambda r:r['sample_id']),min(8,len(rs)))
    assert len({r['sample_id'] for r in chosen})==len(chosen)
    return sorted(chosen,key=lambda r:r['sample_id'])

def backward_ce(model,e,weight,seed,device='cuda:0',scale=1.,chunk=128):
    import torch
    torch.manual_seed(seed)
    if str(device).startswith('cuda'):torch.cuda.manual_seed_all(seed)
    loss=u.assistant_loss(model,e,device,chunk);v=float(loss.detach())
    if not math.isfinite(v):raise RuntimeError('Nonfinite training CE: '+e['sample_id'])
    (loss*(weight*scale)).backward();del loss
    return {'mean_CE':v,'weighted_CE':v*weight}

def repeat_detail(text):
    words=re.findall(r'\w+|[^\w\s]',text.casefold())
    grams=Counter(tuple(words[i:i+8]) for i in range(max(0,len(words)-7)))
    maximum=max(grams.values(),default=0)
    excess=sum(max(0,n-1) for n in grams.values())/max(1,sum(grams.values()))
    sentences=Counter(' '.join(re.findall(r'\w+',s.casefold())) for s in re.split(r'(?<=[.!?;])\s+',text) if len(s.split())>=6)
    severe=(len(words)>=80 and maximum>=8 and excess>=.35 and max(sentences.values(),default=0)>=4)
    return {'maximum_8gram_count':maximum,'excess_8gram_fraction':excess,'severe_repetition_risk':severe}

def score_rows(rows):
    from sacrebleu.metrics import BLEU,CHRF,TER
    assert rows
    hyps=[re.sub(r'\s+',' ',r['prediction']).strip() for r in rows]
    refs=[re.sub(r'\s+',' ',r['reference']).strip() for r in rows]
    out={'n':len(rows),'caps':sum(r['hit_length_limit'] for r in rows),
         'empty':sum(not x for x in hyps),
         'severe_repetition_risks':sum(r['repeat']['severe_repetition_risk'] for r in rows)}
    for name,m in [('BLEU',BLEU(tokenize='13a')),('chrF++',CHRF(word_order=2)),('TER',TER())]:
        out[name]={'score':m.corpus_score(hyps,[refs]).score,'signature':str(m.get_signature())}
    return out

def score_grouped(rows):
    out={}
    for typ in ['term','classical_passage']:
        rs=[r for r in rows if r['material_type']==typ]
        if rs:out[typ]=score_rows(rs)
    sources=sorted({r['source_collection'] for r in rows if r['material_type']=='classical_passage'})
    out['by_classical_source']={s:score_rows([r for r in rows if r['source_collection']==s]) for s in sources}
    out['classical_source_macro_chrF']=sum(x['chrF++']['score'] for x in out['by_classical_source'].values())/max(1,len(sources))
    return out

def selection_key(score,step):
    p=score['classical_passage'];t=score['term']
    return(p['severe_repetition_risks'],p['caps']+p['empty'],
           -score['classical_source_macro_chrF'],p['TER']['score'],-t['chrF++']['score'],step)
