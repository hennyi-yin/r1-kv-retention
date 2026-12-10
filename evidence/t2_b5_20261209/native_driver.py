import os,sys,json,runpy,time
from pathlib import Path
root=Path.cwd();sys.path.insert(0,str(root/'tools'));sys.path.insert(0,str(root/'scripts'))
os.environ['PYTHONUTF8']='1'
import torch
from t1_delivery import verify
started=time.time()
print(json.dumps({'python':sys.version,'torch':torch.__version__,'cpu_capability':torch.backends.cpu.get_cpu_capability(),'worktree':str(root)}),flush=True)
result=verify(root/'artifacts/t1_delivery_20261209',root/'results/t1_release_downloads',full=True)
result.update(seconds=time.time()-started,torch=torch.__version__,cpu_capability=torch.backends.cpu.get_cpu_capability(),model_execution=False)
Path('Z:/output/native_receipt.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result),flush=True)
sys.argv=['t2_v31_freeze.py','verify','--package',str(root/'artifacts/t2_v31_freeze_20261206')]
runpy.run_path(str(root/'scripts/t2_v31_freeze.py'),run_name='__main__')
