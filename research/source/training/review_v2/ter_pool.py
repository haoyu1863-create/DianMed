"""CPU-only helper. No torch import or inherited CUDA process state."""
import json,sys,multiprocessing
from sacrebleu.metrics import TER
metric=TER()
def stat(item):
    hyp,refs=item
    return metric._compute_segment_statistics(hyp,dict(ref_words=refs))
if __name__=='__main__':
    data=json.load(sys.stdin)
    with multiprocessing.get_context('fork').Pool(min(8,len(data))) as pool:
        out=pool.map(stat,data,chunksize=1)
    print(json.dumps(out))
