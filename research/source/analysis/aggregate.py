import gzip
from pathlib import Path
import sys
export_dir=Path(__file__).resolve().parent
src=(export_dir/'paired_final.py').read_text(encoding='utf8')
src=src.replace('def boot(tab):','def boot(tab):').replace('   return np.array([estimate(x,k) for x in weights@agg])',"""   aggregates.setdefault(label+'/'+k,[]).append(agg.astype(int).tolist())
   assert np.max(abs(agg-np.rint(agg)))<1e-9
   return 0""").replace("  l,h=np.quantile(diff,[.025,.975])","  l,h=None,None").replace(" with (art/name).open", " return\n with (art/name).open")
for family in ['full','prompt']:
 sys.argv=['paired_final.py',family]
 aggregates={}
 exec(compile(src,'paired_final.py','exec'))
 assert len(aggregates)==(44 if family=='full' else 72)
 with gzip.open(export_dir/(family+'_groups.json.gz'),'wt',encoding='utf8') as f:json.dump(aggregates,f,separators=(',',':'))
