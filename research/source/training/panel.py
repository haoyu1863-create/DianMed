"""Uniform batched validation, with a paired singleton sensitivity check."""
import os, sys, time, json, gc
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
import torch
import run_weight_ablation as a
import run_fullft as r
u=a.u
torch.set_num_threads(8)
out=Path(sys.argv[1])
cfg,train,batches,dev=a.verify_inputs()
del train
plan=a.read(out/'ablation_plan.json')
assert plan['input_manifest']==u.sha(a.HERE/'incoming/manifest.json')
torch.backends.cuda.matmul.allow_tf32=cfg['TF32']
step=plan['target_steps']
tok=r.tokenizer(a.HERE/'model')
prompts=[u.token_ids(tok.apply_chat_template([{'role':'user','content':u.user_text(x)}],
             tokenize=True,add_generation_prompt=True,truncation=False)) for x in dev]
assert len(set(x['sample_id'] for x in dev))==len(dev)

@torch.inference_mode()
def decode(model,idx):
    width=max(len(prompts[i]) for i in idx)
    cap=cfg['term_max_new_tokens' if dev[idx[0]]['material_type']==a.TERM else 'validation_passage_max_new_tokens']
    ids=torch.tensor([[tok.pad_token_id]*(width-len(prompts[i]))+prompts[i] for i in idx],device='cuda')
    mask=torch.tensor([[0]*(width-len(prompts[i]))+[1]*len(prompts[i]) for i in idx],device='cuda')
    result=model.generate(input_ids=ids,attention_mask=mask,max_new_tokens=cap,
        eos_token_id=tok.eos_token_id,pad_token_id=tok.pad_token_id,logits_to_keep=1,
        use_cache=True,**cfg['generation'])[:,width:].tolist()
    records=[]
    for i,seq in zip(idx,result,strict=True):
        row=dev[i]
        stopped=tok.eos_token_id in seq
        if stopped: seq=seq[:seq.index(tok.eos_token_id)]
        pred=tok.decode(seq,skip_special_tokens=True)
        records.append(dict(sample_id=row['sample_id'],source_collection=row['source_collection'],
              material_type=row['material_type'],reference=row['output'],prediction=pred,
              hit_length_limit=not stopped and len(seq)>=cap,repeat=r.h.repeat_detail(pred)))
    return records

def evaluate(arm,weights):
    dst=arm/'batch_eval'
    dst.mkdir(exist_ok=True,parents=True)
    path=dst/'predictions.jsonl'
    fingerprint=dict(script=u.sha(Path(__file__)),model=u.sha(weights/'model.safetensors'),
                     plan=u.sha(out/'ablation_plan.json'),torch=str(torch.__version__))
    if (dst/'identity.json').exists(): assert a.read(dst/'identity.json')==fingerprint
    else: u.savej(dst/'identity.json',fingerprint)
    records={x['sample_id']:x for x in u.read_progress(path)}
    if len(records)<len(dev):
        model=r.AutoModelForCausalLM.from_pretrained(weights,dtype=torch.bfloat16,device_map={'':'cuda:0'},
             attn_implementation='sdpa',local_files_only=True,trust_remote_code=False).eval()
        with path.open('a',encoding='utf8',buffering=1) as f:
            for task in (a.TERM,a.PASSAGE):
                ordered=sorted([i for i,x in enumerate(dev) if x['material_type']==task],key=lambda i:len(prompts[i]))
                for start in range(0,len(ordered),12):
                    idx=ordered[start:start+12]
                    if all(dev[i]['sample_id'] in records for i in idx): continue
                    tick=time.monotonic()
                    block=decode(model,idx)
                    if any(not x['prediction'].strip() for x in block):
                        print('empty prediction',arm,start,flush=True)
                    for x in block:
                        if x['sample_id'] not in records:
                            records[x['sample_id']]=x
                            f.write(json.dumps(x,ensure_ascii=False)+'\n')
                    r.status(dst,'validation',completed=len(records),total=len(dev))
                    print(arm,len(records),round(time.monotonic()-tick,2),flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    assert len(records)==len(dev) and len(u.read_progress(path))==len(dev)
    rows=[records[x['sample_id']] for x in dev]
    scores=r.h.score_grouped(rows)
    u.savej(dst/'scores.json',scores)
    r.status(dst,'complete',completed=len(rows))
    return scores,{x['sample_id']:x['prediction'] for x in rows}

scores,preds={},{}
if not (out/'base').exists() or not (out/'base/batch_eval/scores.json').exists():
    a.verify_model(cfg,a.HERE/'model',False)
scores['base'],preds['base']=evaluate(out/'base',a.HERE/'model')
if not (out/'singleton_check.json').exists():
    model=r.AutoModelForCausalLM.from_pretrained(a.HERE/'model',dtype=torch.bfloat16,device_map={'':'cuda:0'},
             attn_implementation='sdpa',local_files_only=True,trust_remote_code=False).eval()
    sample=[]
    for task,n in ((a.TERM,4),(a.PASSAGE,8)):
        ids=sorted([i for i,x in enumerate(dev) if x['material_type']==task],key=lambda i:len(prompts[i]))
        sample.extend(ids[int((j+.5)*len(ids)/n)] for j in range(n))
    checks=[decode(model,[i])[0] for i in sample]
    for x in checks: x['same_text']=x['prediction']==preds['base'][x['sample_id']]
    u.savej(out/'singleton_check.json',checks)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    if not all(x['same_text'] for x in checks): print('Batch sensitivity detected. Compare within batch protocol only.')
for key in plan['arm_percent_passage']:
    arm=out/f'passage_{int(key):02}'
    weights=arm/f'model_step_{step:04}'
    assert (weights/'COMPLETE').exists()
    assert a.read(arm/'protocol.json')['order_hash']==plan['order_hash']
    scores[key],preds[key]=evaluate(arm,weights)
    u.savej(out/'scores.json',scores)
u.savej(out/'comparison.json',dict(scores=scores,paired_chrf_intervals=a.paired_intervals(dev,preds)))
