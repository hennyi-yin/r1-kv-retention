import sys,json
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'scripts'))
import torch
import t3_v3_run as R
root=Path.cwd();plan,jobs=R.load_plan(root/'artifacts/t3_v3/final_plan.json')
train=root/'results/t1_formal_v31_20261207'
slots,report=R.resolve_slots(plan,set(plan['slots']),{s:str(train/(s+'_index.json')) for s in ['main','ablation','control']},None,str(train/'runs'))
assert len(slots)==18 and not report['pending'] and not report['pilot_substitutes']
proof={'pass':True,'resolved_slots':len(slots),'report':report,'torch':torch.__version__,'cpu_capability':torch.backends.cpu.get_cpu_capability()}
Path('Z:/output/slots_receipt.json').write_text(json.dumps(proof,indent=2)+'\n')
print(json.dumps(proof,indent=2),flush=True)
