"""Package completed canonical pilot outputs without editing training evidence."""
import hashlib
import json
import shutil
import sys
import zipfile
import tempfile
from pathlib import Path
sys.path.insert(0,'scripts')
from t1.queue import file_hash, write_atomic
from t1_native import sources
from t2v3.audit import verify_run
from t2v3.evaluation import verify_diagnosis

root=Path.cwd()
batch=root/'results/t1_v31_pilots_20261206'
execution=json.loads((batch/'execution.json').read_text(encoding='utf-8'))
assert execution['status']=='complete'
handoff=json.loads((batch/'trained_handoff.json').read_text(encoding='utf-8'))
assert handoff['pass'] and handoff['pairs']==4
assert execution['source_hashes']==sources()
diagnosis=verify_diagnosis(batch/'diagnosis/summary.json')
out=root/'artifacts/t1_v31_pilots_20261206'
out.mkdir(exist_ok=False)
runs={}
for regime in ['fixed','shock']:
    name=f'v3-pilot-{regime}-s7917'
    runs[name]=verify_run(batch/name,require_current=True)
    assert runs[name]['integrity']['pass'] and runs[name]['integrity']['train_episodes']==384
    assert runs[name]['integrity']['optimizer_steps']==12
    assert runs[name]['integrity']['real_model']
    for file in ['config.json','integrity.json','learning.jsonl','validation.jsonl','journal.json','manifest.json']:
        target=out/name/file;target.parent.mkdir(exist_ok=True)
        shutil.copyfile(batch/name/file,target)
import torch
fixed_initial=torch.load(batch/'v3-pilot-fixed-s7917/initial.pt',map_location='cpu',weights_only=True)['policy']
shock_initial=torch.load(batch/'v3-pilot-shock-s7917/initial.pt',map_location='cpu',weights_only=True)['policy']
assert all(torch.equal(v,shock_initial[k]) for k,v in fixed_initial.items())
shutil.copyfile(batch/'execution.json',out/'execution.json')
shutil.copyfile(batch/'trained_handoff.json',out/'trained_handoff.json')
shutil.copyfile(batch/'diagnosis/summary.json',out/'diagnosis.json')
shutil.copyfile(root/'results/run_v31_pilots.py',out/'driver.py')
shutil.copyfile(root/'results/check_v31_trained_handoff.py',out/'trained_handoff_driver.py')
shutil.copyfile(Path(__file__),out/'package_driver.py')
shutil.copyfile(root/'results/t1_v31_gate_bf16/gate.json',out/'gate.json')
shutil.copyfile(root/'results/t1_v31_gate_bf16/target_precision/engineering.json',out/'engineering.json')
all_files=sorted(p for p in batch.rglob('*') if p.is_file())
assert not any(p.suffix=='.lock' for p in all_files)
inventory={p.relative_to(batch).as_posix():file_hash(p) for p in all_files}
write_atomic(out/'raw_inventory.json',inventory)
with zipfile.ZipFile(out/'raw_runs.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
    for p in all_files:archive.write(p,p.relative_to(batch).as_posix())
with zipfile.ZipFile(out/'raw_runs.zip') as archive:
    assert set(archive.namelist())==set(inventory)
    for name,expected in inventory.items():assert hashlib.sha256(archive.read(name)).hexdigest()==expected,name
    with tempfile.TemporaryDirectory(prefix='t1-pilot-reproduction-') as temporary:
        archive.extractall(temporary)
        for regime in ['fixed','shock']:
            assert verify_run(Path(temporary)/f'v3-pilot-{regime}-s7917',require_current=True)['integrity']['pass']
passed=all(m['assessment']['decision']=='proceed_to_frozen_main' for m in diagnosis['pilot_metrics'])
summary={'scope':'real BF16 development pilots, one shared policy seed; no final research claim',
    'real_pilots_completed':2,'train_episodes':768,'optimizer_steps':24,
    'independent_validation_cases':24,'diagnostic_rows':diagnosis['episodes'],
    'formal_jobs_started':0,'final_split_open':False,'all_pilots_meet_existing_acceptance':passed,
    'pilot_metrics':diagnosis['pilot_metrics'],
    'runtime_minutes':{j['name']:(j['finished_unix']-j['started_unix'])/60 for j in execution['jobs']},
    'raw_inventory_files':len(inventory),'raw_runs_zip_sha256':file_hash(out/'raw_runs.zip')}
summary['restored_runs_independently_verified']=2
summary['matched_initial_policy_tensors']=True
summary['trained_native_T3_pairs']=handoff['pairs']
write_atomic(out/'summary.json',summary)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,2,figsize=(10,3.6))
for regime in ['fixed','shock']:
    d=out/f'v3-pilot-{regime}-s7917'
    learn=[json.loads(line) for line in (d/'learning.jsonl').read_text().splitlines()]
    validation=[json.loads(line) for line in (d/'validation.jsonl').read_text().splitlines()]
    axes[0].plot([r['update'] for r in learn],[r['proxy_reward_mean'] for r in learn],marker='.',label=regime)
    axes[1].plot([r['update'] for r in validation],[r['score'] for r in validation],marker='o',label=regime)
axes[0].set(title='Training prefix-survival proxy',xlabel='Optimizer update',ylabel='Mean proxy reward')
axes[1].set(title='ID validation generated EM',xlabel='Optimizer update',ylabel='EM (24 cases, 2 schedules)')
for ax in axes:ax.set_ylim(0,1);ax.grid(alpha=.25);ax.legend()
fig.suptitle('Canonical BF16 v3.1 pilots: seed 7917, development only')
fig.tight_layout();fig.savefig(out/'pilot_curves.png',dpi=160);plt.close(fig)
lines=['# T1 real v3.1 pilot execution — 2026-12-06','',
    'The canonical fixed and shock pilots have completed on RTX 5070 using the pinned Qwen3-1.7B model in BF16. Both configurations retain the T2 learning method, reward, hyperparameters, 12 updates, 8 cases/update and 4 rollouts/case. Training core bytes match T2 `10657d4`; no method tuning or final-set access occurred.', '',
    '## Execution and integrity','',
    '- Two pilots, 384 prefix-only training episodes each (768 total), with 12 optimizer updates each.',
    '- Canonical run verification passes for both outputs. Frozen-model hashes, finite gradients, unchanged projection, prefix-only training and checkpoint reload checks pass.',
    '- Independent canonical diagnosis: 360 prediction-bearing rows on 24 validation cases. Baselines are shared, not duplicated into independent samples. Selection and pilot diagnosis use fixed_448/id_shock only, not final early/late schedules.',
    '- T1 trained-checkpoint smoke: four native T2/T3 pairs (two selected policies, early/late, one published validation case) match in retained prefix positions and generated answer. This is engineering only: no EM scoring, checkpoint selection or OOD tuning.',
    '- The raw archive was independently extracted to a temporary directory and both restored runs passed canonical current-source verification.',
    '- Complete raw outputs (including all update checkpoints and diagnosis rows) are archived in `artifacts/t1_v31_pilots_20261206/raw_runs.zip`; `raw_inventory.json` records each uncompressed hash. The archive has been read back and checked file by file.',
    '- Historical T1 untrained profiles and historical v2 pilots are not counted as these runs. Formal training remains unstarted.', '',
    '## Existing acceptance outcome','',
    '| Pilot | Initial EM | Selected EM | Best ID baseline | Gain vs initial | Gain vs baseline | Reward-varying groups | Proxy/EM correlation | Decision |',
    '|---|---:|---:|---|---:|---:|---:|---:|---|']
for m in diagnosis['pilot_metrics']:
    i=runs[m['run_id']]['integrity']
    rho=m['proxy_em_correlation']
    lines.append(f"| {m['run_id']} | {i['initial_validation']:.4f} | {i['best_validation']:.4f} | {m['strongest_validation_baseline']} | {m['validation_gain_vs_initial']:+.4f} | {m['validation_gain_vs_baseline']:+.4f} | {m['groups_with_reward_variation']:.4f} | {rho if rho is not None else 'undefined'} | {m['assessment']['decision']} |")
lines+=['','Acceptance thresholds are unchanged: full-cache EM >= 0.90, reward-varying groups >= 0.20, at least +5 percentage points against both initialization and the strongest ID baseline, proxy/EM correlation >= 0.20, and all engineering/boundary checks. Engineering integrity alone does not authorize formal training.', '',
    'Both pilots pass all existing criteria.' if passed else 'At least one pilot fails the existing acceptance criteria. No training freeze or formal job is authorized by this result. Preserve the negative evidence and have T2 review the failed criteria; do not silently change the reward, thresholds, validation sets or training budget.', '',
    'The strongest pilot ID baseline is random at 54.17% on fixed_448/id_shock. This differs from the 50% Task P early/late validation average used to select the final primary baseline; the two distributions must not be conflated.', '',
    'This is one shared policy seed and 24 repeatedly evaluated validation cases. It is not a final-test result or a measure of training-seed uncertainty. Proxy/EM correlations are descriptive across pooled methods on repeated cases.', '',
    '## Measured elapsed time','',
    '| Stage | Minutes |','|---|---:|']
for name,minutes in summary['runtime_minutes'].items():lines.append(f'| {name} | {minutes:.2f} |')
lines+=['','![Pilot training curves](../artifacts/t1_v31_pilots_20261206/pilot_curves.png)','',
    '## Reproduction and handoff','',
    'Extract the raw archive to a fresh directory. The original output files and absolute provenance paths are retained byte-for-byte; do not edit them to relocate a diagnosis. `python scripts/t2v3_run.py verify-run --run <restored-run>` verifies each restored run against current core sources. For a new diagnosis, supply both restored `best.pt` paths and a matching local BF16 gate to `t2v3_run.py diagnose` with a fresh output directory. The archived driver records the original sequence and exact commands in `execution.json`.', '',
    'T2 owns the learning diagnosis and acceptance decision. T1 supplies execution and artifacts. Formal training and T3 final evaluation require their predeclared freeze and are not started by this pilot batch.','']
(root/'docs/T1_V31_PILOT_RESULTS.md').write_text('\n'.join(lines),encoding='utf-8',newline='\n')
write_atomic(out/'inventory.json',{p.relative_to(out).as_posix():file_hash(p) for p in out.rglob('*') if p.is_file()})
print(json.dumps(summary,indent=2))
