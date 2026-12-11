"""Development-only target-machine acceptance; never opens a final split."""
import hashlib,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path('C:/Users/25696/.codex/worktrees/supp-review/r1-kv-retention')
BASE=ROOT/'results/t1_supp_acceptance_20261211'
OLD=Path('C:/Users/25696/Documents/ChatGPT/r1-t1-v31/results/t1_formal_v31_20261207')
PY=sys.executable
os.environ.update(PYTHONUTF8='1',R1_MODEL_DIR='C:/Users/25696/Documents/ChatGPT/6885-FinalProject/models/Qwen3-1.7B',HF_HUB_OFFLINE='1')
gate=json.loads((BASE/'gate/gate.json').read_text(encoding='utf-8'))
assert gate['pass'] and gate['target_precision_numerics_pass']
plan=BASE/'development_plan.json';p=json.loads(plan.read_text(encoding='utf-8'));assert p['purpose']=='development' and p['split']=='validation' and p['jobs']==219
out=BASE/'smoke';out.mkdir(exist_ok=True)
idx=['--index',f'main={OLD}/main_index.json','--index',f'ablation={OLD}/ablation_index.json','--checkpoint-root',str(OLD/'runs')]
cmd=[PY,'scripts/t3_supp_run.py','run','--plan',str(plan),*idx,'--run-id','t1-supp-development','--output',str(out),'--log-every','30']
def run(args,log):
    with (BASE/log).open('w',encoding='utf-8') as f:
        code=subprocess.run(args,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT).returncode
    if code:raise RuntimeError(f'{log}: exit {code}')
def rows(path):return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x]
started=time.time()
run(cmd+['--limit','31'],'smoke_first.log')
first=rows(out/'results.jsonl');assert len(first)==31 and all(x['status']=='ok' for x in first)
initial_bytes=(out/'results.jsonl').read_bytes()
run(cmd,'smoke_resume.log')
final=rows(out/'results.jsonl');assert len(final)==219 and all(x['status']=='ok' and x['split']=='validation' for x in final)
assert (out/'results.jsonl').read_bytes().startswith(initial_bytes)
run([PY,'scripts/t3_supp_run.py','score','--plan',str(plan),'--results',str(out/'results.jsonl'),'--output',str(out/'scored.jsonl')],'smoke_score.log')
run([PY,'scripts/t3_supp_run.py','check','--plan',str(plan),'--scored',str(out/'scored.jsonl'),'--run-configs',str(out),'--output',str(BASE/'smoke_check.json')],'smoke_check.log')
check=json.loads((BASE/'smoke_check.json').read_text(encoding='utf-8'));assert check['pass']
receipt={'scope':'development-only execution acceptance, not supplementary final results','pass':True,'plan_id':p['plan_id'],'jobs':len(final),'unique_cases':len({x['case_id'] for x in final}),'first_stop':31,'resumed_jobs':188,'original_rows_byte_preserved':True,'coverage':check,'seconds':time.time()-started,'new_training_started':False,'supplementary_final_opened':False,'gate_sha256':hashlib.sha256((BASE/'gate/gate.json').read_bytes()).hexdigest()}
(BASE/'acceptance.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
print(json.dumps(receipt,indent=2),flush=True)
