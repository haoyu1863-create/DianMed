"""Single-prompt greedy decoding. Frozen 300 validation passages, no scoring input in the prompts."""
import sys,os,json,time,gc
from pathlib import Path
import torch
import run_weight_ablation as a
import run_fullft as r
u=a.u
W=Path('review_v2/singleton');W.mkdir(exist_ok=True,parents=True)
torch.set_num_threads(8)
freeze=a.read(Path('glossary_freeze.json'))
assert u.sha('glossary.json')==freeze['glossary_sha256']
assert u.sha('incoming/passages_300.jsonl')==freeze['panel_sha256']
gloss=a.read(Path('glossary.json'))
dev=u.readjl('incoming/passages_300.jsonl')
assert len(dev)==len(gloss)==300 and sum(map(bool,gloss.values()))==225
assert all(x['split']=='validation' and all(z in x['input'] for z,e in gloss[x['sample_id']]) for x in dev)
cfg=a.read(Path('incoming/reference_run.json'))
torch.backends.cuda.matmul.allow_tf32=cfg['TF32']
tok=r.tokenizer(Path('model'))
cap=cfg['validation_passage_max_new_tokens']
def wrap(s):
    return u.token_ids(tok.apply_chat_template([{'role':'user','content':s}],tokenize=True,add_generation_prompt=True,truncation=False))
def enc(s):
    return tok.encode(s,add_special_tokens=False)
neutral=enc('图书馆的开放时间已张贴在门口。阅览室设在二楼，入口旁边有地图。'*40)
def prompts(x):
    text=u.user_text(x)
    normal=wrap(text)
    refs=gloss[x['sample_id']]
    if not refs:return dict(A=normal,repeat=normal)
    terms=''.join(f'{z} 翻译成 {e}\n' for z,e in refs)
    pref={'original':'参考下面的翻译：\n','strict':'请严格使用以下术语译法，不得替换：\n',
          'flexible':'以下译法仅供参考，请按上下文调整：\n'}
    res=dict(A=normal,repeat=normal)
    unrelated='图书馆的开放时间已张贴在门口。阅览室设在二楼，入口旁边有地图。'
    for k,v in pref.items():
        t=wrap(v+terms+text)
        res[k]=t
        # Unrelated source-free text, matched to the exact number of added token IDs.
        prefix=neutral
        n=len(t)-len(normal)
        assert 0<n<=len(prefix)
        prefix=prefix[:n]
        while '�' in tok.decode(prefix):
            prefix=prefix[:-1]
        fill=enc('。')
        assert len(fill)==1
        prefix=prefix+fill*(n-len(prefix))
        other=wrap(unrelated+text)
        start=next(i for i,(l,r0) in enumerate(zip(normal,other)) if l!=r0)
        assert start>0 and tok.decode(normal[start:]).startswith(text[:5])
        res[k+'_placebo']=normal[:start]+prefix+normal[start:]
        assert len(res[k+'_placebo'])==len(t)
        assert text in tok.decode(res[k+'_placebo'])
    return res
tasks={x['sample_id']:prompts(x) for x in dev}
assert max(len(t) for task in tasks.values() for t in task.values())+cap<a.read(Path('model/config.json'))['max_position_embeddings']
order=['A','original','strict','flexible','original_placebo','strict_placebo','flexible_placebo','repeat']
if '--plan' in sys.argv:
    print(len(tasks),sum(map(len,tasks.values())),tok.decode(next(t['original_placebo'] for t in tasks.values() if 'original' in t))[:18])
    sys.exit()
@torch.inference_mode()
def generate(model,ids):
    xx=torch.tensor([ids],device='cuda')
    yy=model.generate(input_ids=xx,attention_mask=torch.ones_like(xx),use_cache=True,
        eos_token_id=tok.eos_token_id,pad_token_id=tok.pad_token_id,logits_to_keep=1,
        max_new_tokens=cap,**cfg['generation'])[0,len(ids):].tolist()
    stopped=tok.eos_token_id in yy
    if stopped:yy=yy[:yy.index(tok.eos_token_id)]
    return tok.decode(yy,skip_special_tokens=True),len(yy),not stopped and len(yy)>=cap
summary={}
for key,modeldir in [('passage_10',Path('runs/main/passage_10/model_step_0400')),('base',Path('model'))]:
    ident=a.read(Path('runs/main')/key/'batch_eval/identity.json')
    assert ident['model']==u.sha(modeldir/'model.safetensors') and ident['torch']==str(torch.__version__)
    dst=W/key;dst.mkdir(exist_ok=True)
    meta=dict(checkpoint=ident,script=u.sha(__file__),prompts=u.digest(tasks),generation=cfg['generation'],batch_size=1,cap=cap)
    if (dst/'identity.json').exists():assert a.read(dst/'identity.json')==meta
    else:u.savej(dst/'identity.json',meta)
    model=r.AutoModelForCausalLM.from_pretrained(modeldir,dtype=torch.bfloat16,device_map={'':'cuda:0'},attn_implementation='sdpa',local_files_only=True,trust_remote_code=False).eval()
    by={}
    for k in order:
        path=dst/(k+'.jsonl')
        rows=u.read_progress(path)
        seq=[x for x in dev if k in tasks[x['sample_id']]]
        assert [x['sample_id'] for x in rows]==[x['sample_id'] for x in seq[:len(rows)]]
        with path.open('a',encoding='utf8',buffering=1) as f:
            for x in seq[len(rows):]:
                sid=x['sample_id'];ids=tasks[sid][k]
                pred,n,hit=generate(model,ids)
                row=dict(sample_id=sid,prediction=pred,hit_length_limit=hit,generated_tokens=n,prompt_length=len(ids),prompt_digest=u.digest(ids))
                rows.append(row);print(json.dumps(row,ensure_ascii=False),file=f)
                r.status(W,key+'_'+k,completed=len(rows),total=len(seq))
        by[k]={x['sample_id']:x for x in rows}
        assert len(by[k])==len(seq)
        print(key,k,len(rows),flush=True)
    summary[key]=dict(repeat_same=sum(x['prediction']==by['repeat'][sid]['prediction'] for sid,x in by['A'].items()),n={k:len(t) for k,t in by.items()})
    del model;gc.collect();torch.cuda.empty_cache()
u.savej(W/'verified.json',summary)

