from pathlib import Path
import sys,json,hashlib,time
from concurrent.futures import ProcessPoolExecutor
from sacrebleu.metrics import TER
def worker(x):
    return TER()._extract_corpus_statistics([x[0]],[[x[1]]])[0]
def clean(x):return ' '.join(x.split())
def key(pair):return hashlib.sha256(json.dumps(pair,ensure_ascii=False).encode()).hexdigest()
def read(p):return list(map(json.loads,p.read_bytes().splitlines()))
if __name__=='__main__':
    w=Path('.tcm_paper_work/review_v2')
    out=Path(__file__).parent/'ter_stats.jsonl'
    known={x[0] for x in read(out)} if out.exists() else set()
    refs={x['sample_id']:clean(x['output']) for x in read(Path('fullft_cloud/incoming/passages_300.jsonl'))}
    jobs={}
    for p in (w/'singleton').glob('*/*.jsonl'):
        for x in read(p):
            pair=clean(x['prediction']),refs[x['sample_id']]
            if key(pair) not in known:jobs[key(pair)]=pair
    pairs=sorted(jobs.values(),key=lambda q:-len(q[0])*len(q[1]))
    print('TER tasks',len(pairs),flush=True)
    with ProcessPoolExecutor(max_workers=8) as pool,out.open('a',encoding='utf8',buffering=1) as f:
        for j,(pair,stats) in enumerate(zip(pairs,pool.map(worker,pairs,chunksize=1))):
            print(json.dumps([key(pair),stats]),file=f)
            if j%200==0:print(j,flush=True)
    print('done',flush=True)