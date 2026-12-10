"""T1 executes the committed final plan, then validation-only system-cost profiles."""
import argparse,json,os,shutil,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import t3_v3_run as R
from t1.queue import write_atomic,file_hash

ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--resume',action='store_true');a=p.parse_args()
batch=ROOT/'results/t1_final_v31_20261208';batch.mkdir(exist_ok=True)
lock=batch/'queue.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
os.write(fd,str(os.getpid()).encode());os.close(fd)
try:
    plan_path=ROOT/'artifacts/t3_v3/final_plan.json';plan,jobs=R.load_plan(plan_path)
    assert plan['split']=='final' and len(jobs)==20544 and R.sources()==plan['sources']
    assert not R.git_state()['dirty_tracked_sources']
    trainroot=ROOT/'results/t1_formal_v31_20261207'
    trained=json.loads((trainroot/'execution.json').read_text())
    assert trained['status']=='complete' and sum(j['status']=='complete' for j in trained['jobs'])==15
    indexes={s:str(trainroot/(s+'_index.json')) for s in ['main','ablation','control']}
    for s,n in [('main',9),('ablation',3),('control',3)]:
        idx=json.loads(Path(indexes[s]).read_text());assert idx['pass'] and idx['complete_real_runs']==n
    preflight=json.loads((batch/'preflight.json').read_text())
    assert preflight['status']=='ready' and preflight['sources_match_plan'] and preflight['model_assets_match_training']
    assert preflight['plan_id']==plan['plan_id'] and not preflight['checkpoints']['pilot_substitutes']
    assert len(preflight['slots'])==18 and len(preflight['checkpoints']['shared_initialization'])==3
    tiny=json.loads((ROOT/'results/t1_cost_v31_20261208_tiny/summary.json').read_text())
    assert tiny['completion']['pass'] and tiny['actual_checkpoint_slots']==1
    cost_script=ROOT/'results/t1_trained_cost_v31.py'
    identity={'plan_id':plan['plan_id'],'matrix_hash':plan['matrix_hash'],
        'plan_sha256':file_hash(plan_path),'jobs_sha256':file_hash(R.jobs_path(plan_path)),
        'sources':plan['sources'],'checkpoint_index_sha256':{s:file_hash(v) for s,v in indexes.items()},
        'checkpoint_slots':preflight['slots'],'model_assets':plan['expected_model_assets']['assets'],
        'cost_harness_sha256':file_hash(cost_script),'preflight_sha256':file_hash(batch/'preflight.json')}
    state_path=batch/'execution.json'
    if a.resume:
        state=json.loads(state_path.read_text());assert state['identity']==identity,'Final execution identity changed'
        state['status']='running'
    else:
        assert not state_path.exists(),'Use --resume for an existing execution'
        state={'scope':'T1 frozen final execution and validation-only systems costs','identity':identity,
            'code_commit':R.git_state()['commit'],'status':'running','events':[],'started_unix':time.time(),
            'shards':[{'shard':i,'of':12,'expected_jobs':len(jobs[i-1::12]),'status':'pending'} for i in range(1,13)],
            'formal_training_complete':True,'final_evaluation_authorized':True,'final_statistics_owner':'T3'}
    def save():write_atomic(state_path,state)
    save();write_atomic(batch/'execution_binding.json',identity)
    model='C:/Users/25696/Documents/ChatGPT/6885-FinalProject/models/Qwen3-1.7B'
    env={**os.environ,'R1_MODEL_DIR':model,'R1_TOKENIZER_DIR':model,'R1_DEVICE':'cuda','R1_PRECISION':'bf16',
         'PYTHONUTF8':'1','PYTHONUNBUFFERED':'1'}
    def guard():
        assert R.sources()==identity['sources']
        assert R.load_plan(plan_path)[0]['plan_id']==identity['plan_id']
        assert file_hash(plan_path)==identity['plan_sha256'] and file_hash(R.jobs_path(plan_path))==identity['jobs_sha256']
        assert all(file_hash(path)==identity['checkpoint_index_sha256'][s] for s,path in indexes.items())
    def run(name,args):
        guard()
        attempt=sum(e['name']==name for e in state['events'])
        log=batch/(name+f'-attempt{attempt:02d}.log')
        event={'name':name,'argv':[sys.executable,*args],'status':'running','started_unix':time.time(),'log_file':log.name}
        state['events'].append(event);save();print(json.dumps({'started':name}),flush=True)
        with log.open('w',encoding='utf-8') as output:
            child=subprocess.Popen(event['argv'],cwd=ROOT,env=env,stdout=output,stderr=subprocess.STDOUT)
            event['pid']=child.pid;save();code=child.wait()
        event.update(status='success' if code==0 else 'failed',exit_code=code,finished_unix=time.time());save()
        if code:
            state.update(status='failed',failed_event=name);save();raise SystemExit(code)
        guard()
    index_args=[]
    for stage,path in indexes.items():index_args+=['--index',stage+'='+path]
    outputs=[]
    for shard in state['shards']:
        i=shard['shard'];out=batch/f'shard_{i:02d}of12';outputs.append(out)
        if shard['status']=='complete':continue
        shard.update(status='running',started_unix=time.time());save()
        run(f'final-shard{i:02d}', ['scripts/t3_v3_run.py','run','--plan',str(plan_path),*index_args,
            '--checkpoint-root',str(trainroot/'runs'),'--output',str(out),'--run-id','t1-final-v31',
            '--shard',f'{i}/12','--allow-final','--log-every','100'])
        rows=R.read_jsonl(out/'results.jsonl');successful=[r for r in rows if r['status']=='ok']
        expected={R.job_key(j) for j in jobs[i-1::12]}
        assert len(successful)==len(expected) and {R.job_key(r) for r in successful}==expected,'Incomplete/duplicate shard'
        assert all(r['plan_id']==plan['plan_id'] and not r.get('pilot_substitute',False) for r in successful)
        assert all(r['no_resurrection'] and r['policy_calls_after_prefix']==0 and r['evictions_after_prefix']==0 for r in successful)
        shard.update(status='complete',finished_unix=time.time(),successful_jobs=len(successful),
            error_attempts=sum(r['status']!='ok' for r in rows),results_sha256=file_hash(out/'results.jsonl'));save()
    run('score-final',['scripts/t3_v3_run.py','score','--plan',str(plan_path),'--results',
        *[str(o/'results.jsonl') for o in outputs],'--output',str(batch/'scored.jsonl')])
    run('check-final',['scripts/t3_v3_run.py','check','--plan',str(plan_path),'--scored',str(batch/'scored.jsonl'),
        '--run-configs',*[str(o) for o in outputs],'--output',str(batch/'check.json')])
    check=json.loads((batch/'check.json').read_text());assert check['pass'] and check['rows']==20544
    state.update(final_coverage_pass=True,final_predictions_complete_unix=time.time());save()
    # A partial cost attempt is preserved; restart its whole warmup/measurement protocol in a new directory.
    cost_parent=ROOT/'results/t1_cost_v31_20261208';cost_parent.mkdir(exist_ok=True)
    prior=Path(state['cost_output']) if state.get('cost_output') else None
    if prior and (prior/'summary.json').exists() and json.loads((prior/'summary.json').read_text())['completion']['pass']:
        cost_out=prior
    else:
        n=0
        while (cost_parent/f'attempt{n:02d}').exists():n+=1
        cost_out=cost_parent/f'attempt{n:02d}';state['cost_output']=str(cost_out);save()
        assert file_hash(cost_script)==identity['cost_harness_sha256']
        run('trained-system-costs',[str(cost_script),'--output',str(cost_out)])
    cost=json.loads((cost_out/'summary.json').read_text())
    assert cost['completion']['pass'] and cost['measured']==856 and cost['warmups']==214 and cost['actual_checkpoint_slots']==18
    state.update(status='complete',finished_unix=time.time(),trained_costs_pass=True);save()
    print(json.dumps({'status':'complete','final_jobs':20544,'system_cost_measured':856}),flush=True)
except BaseException as error:
    if 'state' in locals() and not isinstance(error,KeyboardInterrupt):
        state.update(status='failed',failure_type=type(error).__name__,failure_message=str(error));save()
    raise
finally:
    lock.unlink(missing_ok=True)
