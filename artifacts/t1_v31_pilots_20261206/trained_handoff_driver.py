import json,os,sys,time
from pathlib import Path
sys.path.insert(0,'scripts')
from t1.queue import write_atomic,file_hash
from t1.runtime import forward
from t1_native import sources
from t2v3_run import real_backend
from t2v3.training import load_policy
from t2v3.data import published_split
from t2v3.rollout import validate_row
from t3.runtime import run_episode

batch=Path('results/t1_v31_pilots_20261206')
assert json.loads((batch/'execution.json').read_text())['status']=='complete'
assert not (batch/'trained_handoff.json').exists()
os.environ.update(R1_DEVICE='cuda',R1_PRECISION='bf16')
started=time.time()
backend=real_backend('results/t1_v31_gate_bf16/gate.json',
    'C:/Users/25696/Documents/ChatGPT/6885-FinalProject/models/Qwen3-1.7B','bf16')
case,_=published_split(backend.tokenizer,'validation',1)[0]
rows=[]
for regime in ['fixed','shock']:
    checkpoint=batch/f'v3-pilot-{regime}-s7917/best.pt'
    policy,state=load_policy(checkpoint,'cuda',backend.identity)
    for schedule in ['early_drop','late_drop']:
        native,_,_=backend.run(case,schedule,'rl',policy,generate=True,synchronized_timing=True)
        validate_row(native,case,schedule)
        t3=run_episode(backend.model,backend.tokenizer,case,schedule,'rl',policy,profile=True,forward_fn=forward)
        agreement=(native['prefix_kept_positions']==t3['prefix_kept_positions'] and native['prediction_raw']==t3['prediction_raw'])
        rows.append({'regime':regime,'checkpoint_sha256':file_hash(checkpoint),
            'selected_update':state['completed_updates'],'schedule':schedule,'native':native,'t3':t3,'agreement':agreement})
        print(json.dumps({'regime':regime,'schedule':schedule,'agreement':agreement}),flush=True)
result={'scope':'T1 engineering smoke only, no EM scoring or checkpoint selection',
    'pass':all(r['agreement'] for r in rows),'pairs':len(rows),'independent_validation_cases':1,
    'source':sources(),'helper_sha256':file_hash(__file__),'final_split_open':False,
    'elapsed_seconds':time.time()-started,'rows':rows}
write_atomic(batch/'trained_handoff.json',result)
if not result['pass']:raise SystemExit('Trained native/T3 interface mismatch; preserve evidence')
