"""Controlled full FT on a fixed training split. Run from the ablation package root."""
from pathlib import Path
import os,sys,time,random,json,gc,shutil
from collections import Counter
from types import SimpleNamespace
import run_weight_ablation as a
u=a.u
W=Path("review_v2")
seed=int(sys.argv[1]);task=sys.argv[2]
name=f"s{seed}_{task}"
out=W/name
out.mkdir(parents=True,exist_ok=True)
base,train,batches,dev=a.verify_inputs()
assert task in ['w0','w10','w50','w100','budget','exclude_bencao','exclude_neijing','exclude_shanghan','exclude_nanjing']
def work(row):
    return row['source_collection'].split('_')[0]
order=[i for block in batches for i in block]
if seed!=20261117:random.Random(seed).shuffle(order)
pct=int(task[1:]) if task.startswith('w') else 100 if task=='budget' else 50
excluded=None
if task.startswith('exclude_'):
    excluded=task[8:]
    order=[i for i in order if not (train[i]['material_type']==a.PASSAGE and work(train[i])==excluded)]
    assert all(work(train[i])!=excluded for i in order if train[i]['material_type']==a.PASSAGE)
    assert 15279<len(order)<26238
    assert any(work(x)==excluded for x in dev)
if task=='budget':
    usable=[i for i in order if train[i]['material_type']==a.PASSAGE]
    rng=random.Random(seed);extra=[]
    while len(extra)<15279:
        block=usable.copy();rng.shuffle(block);extra.extend(block)
    it=iter(extra)
    order=[i if train[i]['material_type']==a.PASSAGE else next(it) for i in order]
    assert len(set(order))==10959 and len(order)==26238
batches=[order[i:i+8] for i in range(0,len(order),8)]
counts=dict(Counter(train[i]['material_type'] for i in order))
if task!='budget':assert len(set(order))==len(order)
if task.startswith('w'):assert len(batches)==3280 and counts==base['train_by_material']
cfg={**base,'seed':seed,'train_examples':len(order),'train_by_material':counts,'optimizer_steps':len(batches)}
if task=='budget':
    cfg.update(task_weights={a.PASSAGE:1.,a.TERM:0.},task_objective={a.PASSAGE:1.,a.TERM:0.})
else:cfg=a.arm_config(cfg,pct)
spec=dict(seed=seed,task=task,steps=len(batches),counts=counts,unique=len(set(order)),excluded=excluded,
          weight=cfg['task_weights'],batch_digest=u.digest(batches),manifest=u.sha('incoming/manifest.json'),
          plan_version=1,runner=u.sha(__file__),lr=cfg['learning_rate'],warmup=cfg['warmup_steps'],test_used=False)
if 'w'==task[0]:assert len(set(order))==26238
if (out/'plan.json').exists():assert spec==a.read(out/'plan.json')
else:u.savej(out/'plan.json',spec)
if '--plan' in sys.argv: print(name,spec['steps'],counts,spec['batch_digest'][:8]);sys.exit()
if (out/'verified.json').exists():sys.exit()
import torch
import run_fullft as r
torch.set_num_threads(8)
torch.backends.cuda.matmul.allow_tf32=cfg['TF32']
a.verify_model(base,a.HERE/'model',False)
a.check_room(torch,'train')
original=u.assistant_loss
def loss(model,row,device,chunk):
    long=len(row['ids'])>512
    if long!=model.is_gradient_checkpointing:
        if long:model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        else:model.gradient_checkpointing_disable()
    return original(model,row,device,chunk)
u.assistant_loss=loss
protocol=a.state_metadata(out,spec,cfg,torch)
steps=len(batches)
disk=Path('/dev/shm/dianmed_v2')/name
disk.mkdir(parents=True,exist_ok=True)
target=out/f'model_step_{steps:04}'
if not target.is_symlink():target.symlink_to(disk,target_is_directory=True)
assert target.resolve()==disk and disk.parent==Path('/dev/shm/dianmed_v2')
if not (target/'COMPLETE').exists():
    assert shutil.disk_usage(disk).free>4*2**30
    for path in (out/'training.jsonl',out/'status.json'):
        if path.exists():path.rename(path.with_suffix('.interrupted_'+str(time.time_ns())))
r.status(out,'start',total_steps=steps)
a.train_arm(r,torch,out,cfg,protocol,train,batches,SimpleNamespace(steps=steps,save_every=0,keep_resume=False))
assert (target/'COMPLETE').is_file()
gc.collect();torch.cuda.empty_cache()
raw=u.readjl(out/'training.jsonl')
assert [x['step'] for x in raw]==list(range(1,steps+1)) and raw[-1]['examples']==len(order)
# Use archived validation decoder and scoring verbatim, retaining all validation predictions.
del train,batches,order
src=Path('panel.py').read_text()
context={'__file__':str(Path('panel.py').resolve()),'a':a,'r':r,'u':u,'gc':gc,'time':time,'json':json,'torch':torch,
         'cfg':base,'dev':dev,'out':out,'Path':Path}
context['tok']=r.tokenizer(a.HERE/'model')
context['prompts']=[u.token_ids(context['tok'].apply_chat_template([{'role':'user','content':u.user_text(x)}],
    tokenize=True,add_generation_prompt=True,truncation=False)) for x in dev]
u.savej(out/'ablation_plan.json',spec)
exec(compile(src[src.index('@torch.inference_mode()'):src.index('scores,preds={},{}')],'panel.py','exec'),context)
scores,pred=context['evaluate'](out,target)
assert len(pred)==332 and set(pred)=={x['sample_id'] for x in dev}
data=u.readjl(out/'batch_eval/predictions.jsonl')
assert len(data)==332 and {x['sample_id']:x['reference'] for x in data}=={x['sample_id']:x['output'] for x in dev}
summary=dict(steps=steps,weight_sha256=u.sha(target/'model.safetensors'),count=len(order) if 'order' in globals() else raw[-1]['examples'],
             prediction_sha256=u.sha(out/'batch_eval/predictions.jsonl'),validation=scores,excluded=excluded,seconds=raw[-1]['seconds'])
if excluded:
    fold=[x for x in data if x['material_type']==a.PASSAGE and work(x)==excluded]
    assert fold and len({x['sample_id'] for x in fold})==len(fold)
    summary['excluded_scores']=r.h.score_grouped(fold)
u.savej(out/'verified.json',summary)
print('verified',name,flush=True)

