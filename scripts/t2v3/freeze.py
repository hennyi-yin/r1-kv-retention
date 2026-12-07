"""Freeze a reviewed candidate matrix after both real pilot diagnostics pass."""
import json
from pathlib import Path
from t2.protocol import digest
from t2v2.training import file_hash,write
from .acceptance import assess_pilot
from .contract import VERSION,matrix,source_identity,validate
from .handoff import audit
from .storage import TRAINER_VERSION


def create(config_dir,runs_dir,diagnosis_path,output):
    diagnosis=json.loads(Path(diagnosis_path).read_text(encoding='utf-8'))
    if diagnosis.get('schema_version')!=VERSION or diagnosis.get('final_split_open') is not False:
        raise ValueError('Validation-only v3 diagnosis required')
    if diagnosis.get('source')!=source_identity():raise ValueError('Stale diagnosis source')
    expected=matrix('pilot',diagnosis.get('backend',{}).get('precision'))
    expected_ids={c['run_id'] for c in expected}
    metrics=diagnosis.get('pilot_metrics',[])
    if len(metrics)!=2 or {m['run_id'] for m in metrics}!=expected_ids:
        raise ValueError('Both fixed and shock pilot metrics required')
    if diagnosis.get('independent_validation_cases')!=24:raise ValueError('Twenty-four validation cases required')
    if any(assess_pilot(m)['decision']!='proceed_to_frozen_main' for m in metrics):
        raise ValueError('Pilot go/no-go has not passed; preserve negative results or debug before cutoff')
    from .evaluation import verify_diagnosis
    diagnosis=verify_diagnosis(diagnosis_path)
    index=audit(config_dir,runs_dir,'pilot')
    if not index['pass']:raise ValueError('Both real pilot checkpoint audits must pass')
    lookup={c['run_id']:c for c in index['checkpoints']}
    if len(diagnosis['checkpoints'])!=2 or {c['run_id'] for c in diagnosis['checkpoints']}!=expected_ids:
        raise ValueError('Both diagnosed checkpoint identities required')
    if any(c['backend']!=diagnosis['backend'] for c in index['checkpoints']):
        raise ValueError('Diagnosis and audited pilot backend differ')
    if any(c['run_id'] not in lookup or c['sha256']!=lookup[c['run_id']]['checkpoint_sha256'] for c in diagnosis['checkpoints']):
        raise ValueError('Diagnosis checkpoints differ from audited pilot best checkpoints')
    jobs=[]
    for stage in ['main','ablation','control']:
        for expected_config in matrix(stage,diagnosis['backend']['precision']):
            path=Path(config_dir)/(expected_config['run_id']+'.json')
            config=validate(json.loads(path.read_text(encoding='utf-8')))
            if config!=expected_config:raise ValueError('Freeze requires declared equal-budget candidates, no silent expansion')
            jobs.append({'run_id':config['run_id'],'config_sha256':digest(config)})
    result={'schema_version':VERSION,'trainer_version':TRAINER_VERSION,'status':'frozen_after_validation_pilots','final_split_open':False,
        'source':source_identity(),'gate_sha256':diagnosis['backend']['gate_sha256'],
        'diagnosis_sha256':file_hash(diagnosis_path),'jobs':jobs,'pilot_index':index,
        'note':'Freezes training only. T1 profiling and T3 Task P/final manifests still require cross-package review.'}
    output=Path(output)
    if output.exists():raise FileExistsError('Do not overwrite an existing freeze')
    write(output,result);return result


def verify(path,config,gate_path):
    frozen=json.loads(Path(path).read_text(encoding='utf-8'))
    if frozen.get('schema_version')!=VERSION or frozen.get('trainer_version')!=TRAINER_VERSION or frozen.get('status')!='frozen_after_validation_pilots' or frozen.get('final_split_open') is not False:
        raise ValueError('Reviewed v3 training freeze required')
    if frozen.get('source')!=source_identity() or frozen.get('gate_sha256')!=file_hash(gate_path):
        raise ValueError('Frozen source/gate differs')
    matches=[j for j in frozen['jobs'] if j['run_id']==config['run_id']]
    if len(matches)!=1 or matches[0]['config_sha256']!=digest(config):raise ValueError('Job differs from frozen config')
