"""T1 system costs on published validation inputs, using all real trained slots."""
import argparse,csv,gc,json,os,random,statistics,subprocess,sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import torch
import t3_v3_run as R
from t1.queue import execute,file_hash,write_atomic
from t1.runtime import forward
from t2.backends import parameter_hash
from t2v3_run import real_backend
from t3.policy import load_checkpoint
from t3.runtime import run_episode

ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--model-dir',default=os.environ.get('R1_MODEL_DIR'));p.add_argument('--run-root',default=str(ROOT/'results/t1_formal_v31_20261207'));p.add_argument('--gate',default=str(ROOT/'artifacts/t1_delivery_20261209/evidence/gate.json'));p.add_argument('--output',required=True);p.add_argument('--resume',action='store_true');p.add_argument('--tiny',action='store_true')
a=p.parse_args();out=Path(a.output)
model=a.model_dir
if not model:raise SystemExit('Set R1_MODEL_DIR or pass --model-dir')
runroot=Path(a.run_root)
indexes={s:str(runroot/(s+'_index.json')) for s in ['main','ablation','control']}
plan,jobs=R.build_plan('validation',2)
if a.tiny:
    jobs=[next(j for j in jobs if j['method_id']=='full_cache' and j['task_id']=='synthetic_priority'),
          next(j for j in jobs if j['slot']=='main:shock:s7917:best' and j['schedule_id']=='early_drop')]
cases=R.verify_inputs(plan,jobs);block_scores=R.scored_inputs(plan,jobs)
slots,slot_report=R.resolve_slots(plan,R.needed_slots(jobs),indexes,None,str(runroot/'runs'))
assert not slot_report['pending'] and not slot_report['pilot_substitutes']
warmups=[];seen=set()
for j in jobs:
    k=tuple(j[x] for x in ['task_id','prompt_version','method_id','schedule_id','slot'])
    if k not in seen:warmups.append({**j,'warmup':True,'repeat':-1});seen.add(k)
measured=[{**j,'warmup':False,'repeat':r} for r in range(2) for j in jobs]
random.Random(31415).shuffle(measured);cells=warmups+measured
snapshot=R.sources()
provenance={'scope':'T1 trained system cost; published validation only; no EM scoring',
    'harness_sha256':file_hash(__file__),'sources':snapshot,'plan_id':plan['plan_id'],
    'index_hashes':{s:file_hash(path) for s,path in indexes.items()},'tiny':a.tiny,
    'measured_repetitions':2,'order_seed':31415,'profile_synchronized':True,
    'empty_allocator_cache_before_every_episode':True,'final_inputs_used':False}
backend=real_backend(str(a.gate),model,'bf16')
policies={}
for s in slots.values():
    path=str(s['path'])
    if path not in policies:
        pol,meta=load_checkpoint(path,'cuda');assert meta['checkpoint_sha256']==s['checkpoint_sha256']
        policies[path]=pol
before={path:{k:v.detach().cpu().clone() for k,v in pol.state_dict().items()} for path,pol in policies.items()}
llm_hash=parameter_hash(backend.model)
counter=0
def callback(cell):
    global counter
    case=cases[(cell['case_id'],cell['prompt_version'])]
    s=slots.get(cell['slot']);pol=policies[str(s['path'])] if s else None
    gc.collect();torch.cuda.synchronize();torch.cuda.empty_cache()
    row=run_episode(backend.model,backend.tokenizer,case,cell['schedule_id'] or 'unconstrained',
        'rl' if s else cell['method_id'],pol,forward_fn=forward,profile=True,
        block_scores=block_scores.get((cell['task_id'],cell['case_id'],cell['method_id'])))
    assert row['no_resurrection'] and row['policy_calls_after_prefix']==0 and row['evictions_after_prefix']==0
    assert bool(row['privileged_labels_used'])==(cell['method_id']=='oracle')
    row.update(method_id=cell['method_id'],checkpoint_slot=cell['slot'],
        checkpoint_sha256=s['checkpoint_sha256'] if s else None,policy_seed=s['policy_seed'] if s else None,
        training_stage=s['training_stage'] if s else None,training_setting=s['training_setting'] if s else None)
    counter+=1
    if counter%25==0:print(json.dumps({'cost_cells_completed':counter,'expected':len(cells)}),flush=True)
    return {'cell':cell,'row':row}
ledger,complete=execute(out,cells,provenance,callback,a.resume)
assert complete['pass'],complete
assert R.sources()==snapshot and file_hash(__file__)==provenance['harness_sha256']
assert parameter_hash(backend.model)==llm_hash
assert all(not x.requires_grad and x.grad is None for x in backend.model.parameters())
for path,pol in policies.items():
    assert all(torch.equal(v.detach().cpu(),before[path][k]) for k,v in pol.state_dict().items())
groups=defaultdict(list)
for e in ledger['cells'].values():
    if e['cell']['warmup']:continue
    row=json.loads((out/e['result_file']).read_text())['row']
    key=(row['task_id'],row['method_id'],row['training_stage'] or '',row['training_setting'] or '',row['schedule_id'] or '')
    groups[key].append(row)
table=[]
for key,rows in sorted(groups.items()):
    item=dict(zip(['task','method','stage','regime','schedule'],key))
    item.update(episodes=len(rows),policy_seeds=','.join(map(str,sorted({r['policy_seed'] for r in rows if r['policy_seed'] is not None}))),
        median_total_ms=statistics.median(r['timings_ms']['total'] for r in rows),
        median_policy_ms=statistics.median(r['timings_ms']['policy'] for r in rows),
        median_compaction_ms=statistics.median(r['timings_ms']['compaction'] for r in rows),
        median_forward_prefix_ms=statistics.median(r['timings_ms']['forward_prefix'] for r in rows),
        median_forward_answer_ms=statistics.median(r['timings_ms']['forward_answer'] for r in rows),
        max_resident_KV_MiB=max(r['peak_resident_kv_bytes'] for r in rows)/2**20,
        max_transient_append_KV_MiB=max(r['peak_transient_append_kv_bytes'] for r in rows)/2**20,
        max_GPU_allocated_GiB=max(r['peak_gpu_allocated_bytes'] for r in rows)/2**30,
        max_incremental_GPU_MiB=max(r['peak_gpu_allocated_bytes']-r['base_gpu_allocated_bytes'] for r in rows)/2**20,
        max_GPU_reserved_GiB=max(r['peak_gpu_reserved_bytes'] for r in rows)/2**30)
    table.append(item)
with (out/'cost_table.csv').open('w',encoding='utf-8',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
summary={'scope':provenance['scope'],'tiny':a.tiny,'completion':complete,'measured':len(measured),'warmups':len(warmups),
    'actual_checkpoint_slots':len(slots),'optimizer_steps':0,'policies_unchanged':True,'LLM_weights_unchanged':True,
    'precision':'bf16','gpu':torch.cuda.get_device_name(),'external_GPU_exclusivity_guaranteed':False,
    'table_rows':len(table),'table_sha256':file_hash(out/'cost_table.csv'),'final_inputs_used':False}
write_atomic(out/'summary.json',summary)
(out/'REPORT.md').write_text('# T1 trained-controller system costs\n\n'
    'Published validation only: two cases per task, all five schedules and the real trained slots, '
    'two measured repetitions plus one warmup per task/prompt/method/slot/schedule. Tiny runs are engineering probes only.\n\n'
    'See cost_table.csv for synchronized medians and peak process allocations. Resident KV includes question/answer append after prefix freeze; '
    'temporary append KV, absolute allocation, incremental allocation and allocator reservation are separate columns. '
    'Controller and compaction timings synchronize CUDA; these measurements are not uninstrumented serving latency. '
    'The allocator cache is cleared before each episode. All controllers stay resident during the profile, consistently across methods.\n\n'
    'Seeds are actual trained policy seeds. Repetitions and cases are engineering observations, not additional independent training runs. '
    'No policy EM or final predictions are analyzed here. Oracle is a privileged reference. Other processes may use the device; '
    'external GPU exclusivity is not guaranteed, so elapsed timings must not be presented as an uncontended benchmark.\n',encoding='utf-8')
print(json.dumps(summary,indent=2),flush=True)
