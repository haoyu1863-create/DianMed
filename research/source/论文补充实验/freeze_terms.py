"""Freeze dictionary, exposure and validation spans before glossary generation."""
import re,json,hashlib,collections,unicodedata
from pathlib import Path
here=Path(__file__).resolve().parent
inc=here.parent/'fullft_cloud/incoming'
src=here.parent/'dataset_rebuild_20261117/tcm_v6_simplified_20261117/train_provenance.jsonl'
out=here/'CompShare_20261215'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p): return [json.loads(l) for l in p.read_text(encoding='utf8').splitlines()]
def write(p,x):
    b=(json.dumps(x,ensure_ascii=False,indent=1)+'\n').encode()
    if p.exists() and b!=p.read_bytes(): raise RuntimeError(f'Frozen file differs: {p}')
    p.write_bytes(b)

def translations(s):
    for v in re.split('[;；]',unicodedata.normalize('NFKC',s)):
        v=' '.join(v.strip(' .').split())
        if not re.fullmatch(r"[a-zA-Z][a-zA-Z'’.,() /-]{1,79}",v) or v.endswith('-'): continue
        if v.lower() in {'chinese','the','and','of','a','an','in','or','to','on','with','from'}: continue
        if '/' not in v: yield v
        elif v.count('/')==1 and re.search(r'[A-Za-z]+/[A-Za-z]+',v):
            for side in (1,2): yield re.sub(r'([a-zA-Z]+)/([a-zA-Z]+)',lambda m:m[side],v)

def main():
    data=rows(src)
    ids=[e['sample_id'] for e in rows(inc/'train_encoded.jsonl')]
    assert ids==[r['sample_id'] for r in data] and all(r['split']=='train' for r in data)
    batches=rows(inc/'batch_plan.jsonl')[:400]
    window=[data[i] for b in batches for i in b['indices']]
    assert len(window)==3200
    terms=[r for r in window if r['material_type']=='term']
    assert len(terms)==1850
    seen={r['group_id'] for r in terms}
    surfaces={r['input'] for r in terms}
    passages='\n'.join(r['input'] for r in window if r['material_type']=='classical_passage')
    lex=collections.defaultdict(list)
    for r in data:
        if r['material_type']=='term' and re.fullmatch('[一-鿿]{2,16}',r['input']):
            lex[r['input']].append(r)
    rank=['WHO2022','WHO2007','WFCMS','PMPH']
    dictionary={}
    for zh,rr in sorted(lex.items()):
        groups={r['group_id'] for r in rr}
        if len(groups)!=1: continue
        variants={}
        for r in sorted(rr,key=lambda r:(rank.index(r['standard']),r['sample_id'])):
            for tr in translations(r['output']): variants.setdefault(tr.lower(),tr)
        if not variants: continue
        g=next(iter(groups))
        dictionary[zh]=dict(group=g,variants=list(variants.values()),seen=g in seen,
            exact=zh in surfaces,in_passage=zh in passages,multiple=len(variants)>1)
    dev=rows(inc/'passages_300.jsonl')
    assert len(dev)==300 and all(x['split']=='validation' for x in dev)
    spans=[];gloss={}
    for x in dev:
        source=x['input']; sid=x['sample_id']; used=set(); hits=[]; i=0
        while i<len(source):
            zh=next((source[i:i+n] for n in range(min(16,len(source)-i),1,-1)
                     if source[i:i+n] in dictionary),None)
            if not zh: i+=1;continue
            meta=dictionary[zh]
            if meta['group'] not in used:
                used.add(meta['group'])
                hits.append(dict(sample_id=sid,cluster=x['group_id'],source=x['source_collection'],
                    zh=zh,offset=i,**meta))
            i+=len(zh)
        chosen=sorted(hits,key=lambda h:(-len(h['zh']),h['offset']))[:8]
        gloss[sid]=[[h['zh'],h['variants'][0]] for h in chosen]
        for h in hits: h['prompted']=h in chosen
        spans.extend(hits)
    assert len(gloss)==300 and not {r['group_id'] for r in data}&{x['group_id'] for x in dev}
    write(out/'term_spans.json',spans)
    write(out/'glossary.json',gloss)
    meta=dict(train_sha256=sha(src),input_manifest=sha(inc/'manifest.json'),dictionary_size=len(dictionary),
        panel_sha256=sha(inc/'passages_300.jsonl'),glossary_sha256=sha(out/'glossary.json'),
        spans_sha256=sha(out/'term_spans.json'),passages_with_hits=sum(bool(v) for v in gloss.values()),
        pairs=len(spans),concepts=len({x['group'] for x in spans}),prompted=sum(x['prompted'] for x in spans),
        exposure={f'term_{int(t)}_passage_{int(p)}':sum(h['seen']==t and h['in_passage']==p for h in spans)
                  for t in (False,True) for p in (False,True)})
    write(out/'glossary_freeze.json',meta)
    print(meta)

if __name__=='__main__':main()
