import sys,json
from pathlib import Path
out=Path(sys.argv[1])
seed=sys.argv[2]
prev=Path('runs/order_'+seed)
plan=json.loads((out/'ablation_plan.json').read_text())
old=json.loads((prev/'ablation_plan.json').read_text())
assert plan['order_hash']==old['order_hash'] and plan['input_manifest']==old['input_manifest']
src=Path('panel.py').read_text().split('scores,preds={},{}')[0]
exec(compile(src,'panel.py','exec'),globals())
arm=out/'passage_100'
assert (arm/'model_step_0400/COMPLETE').exists()
scores,preds=evaluate(arm,arm/'model_step_0400')
assert len(preds)==332
u.savej(out/'verified.json',dict(sha256=u.sha(arm/'model_step_0400/model.safetensors'),scores=scores,order_hash=plan['order_hash']))
