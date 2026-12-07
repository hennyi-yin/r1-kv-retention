import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0,'scripts')
from t1_native import sources
from t1.queue import write_atomic, file_hash
from t2v3.contract import matrix

root=Path.cwd()
batch=root/'results/t1_v31_pilots_20261206'
batch.mkdir(exist_ok=False)
gate=root/'results/t1_v31_gate_bf16/gate.json'
model='C:/Users/25696/Documents/ChatGPT/6885-FinalProject/models/Qwen3-1.7B'
pin=subprocess.check_output(['git','rev-parse','origin/T2'],text=True).strip()
snapshot=sources()
for name,digest in snapshot.items():
    assert hashlib.sha256(subprocess.check_output(['git','show',pin+':'+name])).hexdigest()==digest,name
for config in matrix('pilot'):
    path=root/'configs/t2/v3_bf16'/(config['run_id']+'.json')
    assert json.loads(path.read_text(encoding='utf-8'))==config
    assert json.loads(subprocess.check_output(['git','show',pin+':'+path.relative_to(root).as_posix()]))==config
state={'scope':'real_gpu_canonical_v3_pilots_only','T2_core_identical_to_commit':pin,
       'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
       'source_hashes':snapshot,'gate_sha256':file_hash(gate),'started_unix':time.time(),
       'status':'running','jobs':[],'formal_training_started':False,'final_split_open':False}
def save():write_atomic(batch/'execution.json',state)
save()
env={**os.environ,'R1_MODEL_DIR':model,'R1_TOKENIZER_DIR':model,'PYTHONUTF8':'1','PYTHONUNBUFFERED':'1'}
def run(name,args):
    assert sources()==snapshot,'Core source changed during batch'
    job={'name':name,'argv':[sys.executable,*args],'status':'running','started_unix':time.time(),
         'log_file':name+'.log'}
    state['jobs'].append(job);save()
    print(json.dumps({'started':name}),flush=True)
    with (batch/job['log_file']).open('w',encoding='utf-8') as log:
        proc=subprocess.Popen(job['argv'],cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
        job['pid']=proc.pid;save()
        code=proc.wait()
    job.update(exit_code=code,finished_unix=time.time(),status='success' if code==0 else 'failed');save()
    if code:
        state.update(status='failed',finished_unix=time.time());save()
        raise SystemExit(code)
    assert sources()==snapshot,'Core source changed during job'
for regime in ['fixed','shock']:
    name=f'v3-pilot-{regime}-s7917'
    run(name,['scripts/t2v3_run.py','train','--config',f'configs/t2/v3_bf16/{name}.json',
              '--gate',str(gate),'--model-dir',model,'--output',str(batch/name)])
    run(name+'-audit',['scripts/t2v3_run.py','verify-run','--run',str(batch/name)])
run('paired-diagnosis',['scripts/t2v3_run.py','diagnose','--checkpoints',
    str(batch/'v3-pilot-fixed-s7917/best.pt'),str(batch/'v3-pilot-shock-s7917/best.pt'),
    '--gate',str(gate),'--model-dir',model,'--precision','bf16','--output',str(batch/'diagnosis')])
state.update(status='complete',finished_unix=time.time());save()
print(json.dumps({'status':'complete','batch':str(batch)}),flush=True)
