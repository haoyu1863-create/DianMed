"""Run only the independent single-example prompt protocol; never change generation settings."""
import os,runpy,fcntl,time,sys,json
from pathlib import Path
root=Path('review_v2')
lock=open(root/'single.lock','a')
fcntl.flock(lock,fcntl.LOCK_EX)
if (root/'singleton/verified.json').is_file():sys.exit()
import torch
torch.cuda.set_per_process_memory_fraction(.135,device=0)
if torch.cuda.mem_get_info()[0]<7800*1024**2:
    raise RuntimeError("Wait for sufficient headroom")
(root/'single.pid').write_text(str(os.getpid()))
print('single',os.getpid(),time.time(),flush=True)
runpy.run_path('review_v2/singleton.py',run_name='__main__')
print('single_finished',time.time(),flush=True)
