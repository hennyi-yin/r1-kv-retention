"""T1 serial execution of the unchanged, frozen 15-job v3.1 matrix."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,'scripts')
from t1.queue import write_atomic,file_hash
from t1_native import sources,assets
from t2.protocol import digest
from t2v3.contract import matrix
from t2v3.freeze import verify
from t2v3.execution import execution_settings
from t2v3.data import data_provenance
import torch,transformers

p=argparse.ArgumentParser();p.add_argument('--resume',action='store_true');a=p.parse_args()
root=Path.cwd();batch=root/'results/t1_formal_v31_20261207';batch.mkdir(exist_ok=a.resume)
lock=batch/'queue.lock'
fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
try:
    gate=root/'results/t1_v31_gate_bf16/gate.json'
    freeze=root/'artifacts/t2_v31_freeze_20261206/training_freeze.json'
    model='C:/Users/25696/Documents/ChatGPT/6885-FinalProject/models/Qwen3-1.7B'
    env={**os.environ,'R1_MODEL_DIR':model,'R1_TOKENIZER_DIR':model,'PYTHONUTF8':'1','PYTHONUNBUFFERED':'1',
         'R1_DEVICE':'cuda','R1_PRECISION':'bf16'}
    snapshot=sources();g=json.loads(gate.read_text());f=json.loads(freeze.read_text())
    assert g['pass'] and g['target_precision_numerics_pass']
    assert snapshot==g['provenance']['source_hashes']==f['source']
    assert file_hash(gate)==f['gate_sha256']
    verified_assets=assets(model)
    assert verified_assets==g['provenance']['model_assets']
    assert g['provenance']['execution']==execution_settings('cuda')
    assert g['provenance']['gpu']==torch.cuda.get_device_name()
    assert g['provenance']['torch']==str(torch.__version__)
    assert g['provenance']['transformers']==transformers.__version__
    assert g['provenance']['cuda']==torch.version.cuda
    smoke=json.loads((root/'results/t1_runner_validation_20261207_head4779b96/summary.json').read_text())
    assert smoke['coverage']['pass'] and smoke['fix_recheck']['pass'] and smoke['canonical_training_freeze_reverified']
    runner=root/'scripts/t3_v3_run.py'
    assert smoke['source_provenance']['runner_sha256']==file_hash(runner)
    jobs=[]
    # Main first, three declared seeds; prioritize shock without changing any experiment budget.
    priority={'shock':0,'fixed':1,'episode_random':2}
    for stage in ['main','ablation','control']:
        configs=sorted(matrix(stage),key=lambda c:(c['policy_seed'],priority[c['regime']]))
        for c in configs:
            path=root/'configs/t2/v3_bf16'/(c['run_id']+'.json')
            assert json.loads(path.read_text())==c
            verify(freeze,c,gate)
            jobs.append({'run_id':c['run_id'],'stage':stage,'config_path':str(path),
                         'config_sha256':digest(c),'data_provenance':data_provenance(c),
                         'updates':c['updates'],'training_rollouts':c['updates']*c['cases_per_update']*c['group_size'],
                         'status':'pending'})
    assert len(jobs)==15 and sum(j['training_rollouts'] for j in jobs)==23040
    identity={'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        'source_hashes':snapshot,'training_freeze_sha256':file_hash(freeze),'gate_sha256':file_hash(gate),
        'model_assets':verified_assets,'execution':execution_settings('cuda'),
        'runner_sha256':file_hash(runner),'runner_acceptance_plan_id':smoke['plan_id'],
        'runner_acceptance_receipt_sha256':file_hash(root/'results/t1_runner_validation_20261207_head4779b96/summary.json'),
        'training_configs':{j['run_id']:j['config_sha256'] for j in jobs}}
    state_path=batch/'execution.json'
    if a.resume:
        state=json.loads(state_path.read_text())
        assert state['identity']==identity,'Launch identity changed; do not mix experiments'
    else:
        state={'scope':'T1 canonical frozen formal training only','identity':identity,'jobs':jobs,
               'events':[],'started_unix':time.time(),'status':'running','final_evaluation_executed':False}
    def save():write_atomic(state_path,state)
    save()
    def run(name,args):
        assert sources()==snapshot,'Gated training source changed'
        assert file_hash(freeze)==identity['training_freeze_sha256']
        event={'name':name,'argv':[sys.executable,*args],'status':'running','started_unix':time.time()}
        log=batch/(name+f"-attempt{sum(e['name']==name for e in state['events']):02d}.log")
        event['log_file']=log.name;state['events'].append(event);save()
        print(json.dumps({'started':name}),flush=True)
        with log.open('w',encoding='utf-8') as output:
            process=subprocess.Popen(event['argv'],cwd=root,env=env,stdout=output,stderr=subprocess.STDOUT)
            event['pid']=process.pid;save();code=process.wait()
        event.update(exit_code=code,finished_unix=time.time(),status='success' if code==0 else 'failed');save()
        if code:
            state.update(status='failed',failed_event=name);save();raise SystemExit(code)
        assert sources()==snapshot,'Gated training source changed during execution'
    for stage in ['main','ablation','control']:
        for job in [j for j in state['jobs'] if j['stage']==stage]:
            if job['status']=='complete':continue
            folder=batch/'runs'/job['run_id']
            job.update(status='running',started_unix=time.time());save()
            args=['scripts/t2v3_run.py','train','--config',job['config_path'],'--gate',str(gate),
                  '--freeze',str(freeze),'--model-dir',model,'--output',str(folder)]
            if folder.exists():args+=['--resume']
            run(job['run_id'],args)
            run(job['run_id']+'-audit',['scripts/t2v3_run.py','verify-run','--run',str(folder)])
            integrity=json.loads((folder/'integrity.json').read_text())
            assert integrity['pass'] and integrity['real_model']
            assert integrity['optimizer_steps']==48 and integrity['train_episodes']==1536
            job.update(status='complete',finished_unix=time.time(),integrity=integrity,
                       best_checkpoint_sha256=file_hash(folder/'best.pt'))
            save();print(json.dumps({'complete':job['run_id'],'total_complete':sum(j['status']=='complete' for j in state['jobs'])}),flush=True)
        run(stage+'-index',['scripts/t2v3_run.py','audit','--configs','configs/t2/v3_bf16',
                           '--runs',str(batch/'runs'),'--stage',stage,'--output',str(batch/(stage+'_index.json'))])
        assert json.loads((batch/(stage+'_index.json')).read_text())['pass']
    state.update(status='complete',finished_unix=time.time());save()
    print(json.dumps({'status':'complete','formal_jobs':15,'training_rollouts':23040}),flush=True)
finally:
    lock.unlink(missing_ok=True)
