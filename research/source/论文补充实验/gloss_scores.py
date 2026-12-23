"""Local SacreBLEU 2.6.0 validation scoring with cached sentence statistics."""
import json,hashlib,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sacrebleu
from sacrebleu.metrics import CHRF,BLEU,TER
from transfer_analysis import d,read,jl,inc,write_csv
assert sacrebleu.__version__=='2.6.0'

def ter_stats(pair):
    h,r=pair
    return TER()._extract_corpus_statistics([h],[[r]])[0]

def main():
    gloss=read(d/'glossary.json')
    panel=jl(inc/'passages_300.jsonl')
    refs=[' '.join(x['output'].split()) for x in panel]
    masks={'all':list(range(300)),'matched':[i for i,x in enumerate(panel) if gloss[x['sample_id']]]}
    assert len(masks['matched'])==225
    result=[]
    for subdir in ['main','glossary']:
        for model in ['base','passage_10']:
            folder=d/'runs'/subdir/model
            if subdir=='main':folder=folder/'batch_eval'
            path=folder/'predictions.jsonl'
            if not path.exists():
                assert '--final' not in sys.argv
                continue
            data={x['sample_id']:x for x in jl(path) if x['material_type']=='classical_passage'}
            assert len(data)==300
            ordered=[data[x['sample_id']] for x in panel]
            assert [r['reference'] for r in ordered]==[x['output'] for x in panel]
            hyp=[' '.join(x['prediction'].split()) for x in ordered]
            cache=folder/('ter_'+hashlib.sha256(path.read_bytes()).hexdigest()[:16]+'.json')
            if not cache.exists():
                with ProcessPoolExecutor(max_workers=4) as pool:
                    values=list(pool.map(ter_stats,zip(hyp,refs)))
                cache.write_text(json.dumps(values),encoding='utf8')
            stats=read(cache)
            assert len(stats)==300
            for label,idx in masks.items():
                ref=[[refs[i] for i in idx]]
                cand=[hyp[i] for i in idx]
                row=dict(condition=subdir,model=model,subset=label,n=len(idx),
                    BLEU=BLEU(tokenize='13a').corpus_score(cand,ref).score,
                    chrf=CHRF(word_order=2).corpus_score(cand,ref).score,
                    TER=TER()._compute_score_from_stats([sum(stats[i][j] for i in idx) for j in (0,1)]).score,
                    caps=sum(ordered[i]['hit_length_limit'] for i in idx),
                    severe=sum(ordered[i]['repeat']['severe_repetition_risk'] for i in idx),
                    empty=sum(not hyp[i] for i in idx))
                if subdir=='main' and label=='all':
                    prior=read(folder/'scores.json')['classical_passage']
                    for key in ('BLEU','TER','chrf'):
                        assert abs(row[key]-prior['chrF++' if key=='chrf' else key]['score'])<1e-6
                result.append(row)
            print(subdir,model,'verified',flush=True)
    write_csv('gloss_metrics.csv',result)

if __name__=='__main__':main()
