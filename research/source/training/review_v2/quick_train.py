"""Unchanged schedule and denominator. Do not compute zero-weight examples needlessly."""
import json,math,runpy,subprocess,sys,time,re,os,hashlib
from pathlib import Path
import run_weight_ablation as a
import run_fullft as r
import torch
from sacrebleu.metrics import TER
root=Path('review_v2')
original=r.update
orig_stat=TER._compute_segment_statistics
original_score=r.h.score_grouped
memo={}
def pick(rows,cfg):
    active=[e for e in rows if cfg['task_weights'][e['material_type']]!=0]
    # A full zero backward is needed even when AdamW has nonzero moments.
    return active or [min(rows,key=lambda x:len(x['ids']))]
def update(model,params,optimizer,rows,cfg):
    chosen=pick(rows,cfg)
    if len(chosen)==len(rows):
        result=original(model,params,optimizer,rows,cfg)
    else:
        optimizer.zero_grad(set_to_none=True)
        losses=[]
        for e in chosen:
            seed=r.h.row_seed(cfg['seed'],e['sample_id'])
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            weight=cfg['task_weights'][e['material_type']]
            with torch.autocast(device_type='cuda',dtype=torch.bfloat16,cache_enabled=False):
                loss=r.u.assistant_loss(model,e,'cuda:0',cfg['loss_head_chunk_tokens'])
            v=float(loss.detach())
            r.check(math.isfinite(v),'Nonfinite loss '+e['sample_id'])
            (loss*weight/len(rows)).backward()
            losses.append((v,v*weight))
        norm=float(torch.nn.utils.clip_grad_norm_(params,cfg['max_grad_norm'],foreach=False))
        r.check(math.isfinite(norm),'Nonfinite gradient norm')
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        result=dict(weighted_CE=sum(w for _,w in losses)/len(rows),gradient_norm=norm,
                    evaluated_mean_CE=sum(v for v,_ in losses)/len(chosen))
    result.update(evaluated_examples=len(chosen),skipped_zero_weight=len(rows)-len(chosen))
    return result

def key(hyp,kw):return (hyp,tuple(tuple(x) for x in kw['ref_words']))
def cached(self,hypothesis,ref_kwargs):
    k=key(hypothesis,ref_kwargs)
    if k not in memo:memo[k]=orig_stat(self,hypothesis,ref_kwargs)
    return memo[k].copy()
def score(rows):
    m=TER()
    clean=lambda x:re.sub(r'\s+',' ',x).strip()
    refs=m._cache_references([[clean(x['reference']) for x in rows]])
    keys=[key(m._preprocess_segment(clean(x['prediction'])),kw) for x,kw in zip(rows,refs,strict=True)]
    todo=sorted(set(keys).difference(memo),key=lambda k:-(len(k[0])*len(k[1][0])))
    if todo:
        try:
            job=subprocess.run([sys.executable,str(root/'ter_pool.py')],input=json.dumps(todo),capture_output=True,
                text=True,check=True,timeout=600)
            memo.update(dict(zip(todo,json.loads(job.stdout),strict=True)))
        except Exception as e:print('serial TER fallback',e,flush=True)
    TER._compute_segment_statistics=cached
    try:return original_score(rows)
    finally:TER._compute_segment_statistics=orig_stat

def check():
    d=root/'early_20261216'/'passage_100'/'batch_eval'
    rows=a.u.readjl(d/'predictions.jsonl')
    start=time.monotonic()
    assert len(rows)==332 and score(rows)==a.read(d/'scores.json') and len(memo)>0
    print('archived scores EXACT match',len(rows),round(time.monotonic()-start,2),'s',flush=True)
    # Exercise both update implementations with real fused AdamW on a tiny test model.
    torch.cuda.set_per_process_memory_fraction(.02)
    def run(fn):
        p=torch.nn.Parameter(torch.arange(16,device='cuda',dtype=torch.float32)*.01)
        opt=torch.optim.AdamW([p],lr=2e-6,fused=True)
        old=r.u.assistant_loss
        r.u.assistant_loss=lambda model,e,*args:(model-e['ids'][0]).square().mean()
        try:
            vals=[]
            for pat in ['01100001','00000000','11111111','010100','000000']:
                rs=[dict(ids=[i*.03]*(i+1),sample_id=str(i),material_type=t) for i,t in enumerate(pat)]
                stats=fn(p,[p],opt,rs,dict(seed=20261117,task_weights={'1':2.394,'0':0.},
                    max_grad_norm=1.,loss_head_chunk_tokens=128))
                vals.append((stats['weighted_CE'],stats['gradient_norm'],p.detach().tolist(),
                    opt.state[p]['exp_avg'].tolist(),opt.state[p]['exp_avg_sq'].tolist(),opt.state[p]['step'].item()))
            return vals
        finally:r.u.assistant_loss=old
    assert run(original)==run(update)
    print('5 CUDA updates: parameters, AdamW moments, step, weighted CE, norm EXACT',flush=True)
    base,train,batches,dev=a.verify_inputs()
    stats={}
    for pct in (100,0):
        cfg=a.arm_config(base,pct)
        ns=[len(pick([train[i] for i in b],cfg)) for b in batches]
        stats[str(pct)]=dict(steps=len(ns),evaluated=sum(ns),skipped_zero_weight=sum(map(len,batches))-sum(ns))
    print(stats,flush=True)
    a.u.savej(root/'speed_check.json',dict(control=stats,score_match_332=True,adamw_toy=True,
        hashes={x:a.u.sha(root/x) for x in ('quick_train.py','ter_pool.py','full.py')}))
if __name__=='__main__':
    if sys.argv[1]=='--check':check();sys.exit()
    checkdata=a.read(root/'speed_check.json')
    assert all(a.u.sha(root/x)==h for x,h in checkdata['hashes'].items())
    if '--plan' not in sys.argv:
        out=root/f's{sys.argv[1]}_{sys.argv[2]}'
        out.mkdir(exist_ok=True)
        a.u.savej(out/'execution.json',dict(hashes=checkdata['hashes'],ter_workers=8,
            zero_weight='omit zero terms only, preserve original denominator, one zero backward on all-zero steps',
            mean_CE='only on fully evaluated batches; otherwise evaluated_mean_CE for computed examples only'))
    r.update=update
    r.h.score_grouped=score
    runpy.run_path(str(root/'full.py'),run_name='__main__')
