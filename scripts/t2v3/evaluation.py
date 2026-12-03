"""Paired validation diagnostics only. Never materialize or evaluate final cases."""
import json
from pathlib import Path

import torch
from t2.protocol import digest
from t2v2.training import file_hash,write
from .acceptance import assess_pilot
from .contract import VERSION,source_identity
from .task_adapter import proxy_reward,strict_em,validate_reward_pair
from .training import load_policy

BASELINES=['sink_recent','k_norm','random']


def correlation(rows):
    """Descriptive Pearson correlation; no IID p value from repeated method/schedule rows."""
    x=torch.tensor([r['proxy_reward'] for r in rows],dtype=torch.float64)
    y=torch.tensor([r['em'] for r in rows],dtype=torch.float64)
    x=x-x.mean();y=y-y.mean()
    denominator=(x.square().sum()*y.square().sum()).sqrt()
    return float((x*y).sum()/denominator) if denominator>0 else None


def diagnose(checkpoints,backend,output):
    device=next(backend.model.parameters()).device
    policies=[];identities=set()
    for path in map(Path,checkpoints):
        policy,data=load_policy(path,device,backend.identity)
        if data['source']!=source_identity():raise ValueError('Checkpoint source differs from evaluation source')
        config=data['config']
        if config['stage'] not in ['pilot','cpu']:raise ValueError('Development diagnosis accepts pilot or CPU fixture only')
        bank=json.loads((path.parent/'case_bank.json').read_text(encoding='utf-8'))
        if bank['sha256']!=data['case_bank_sha256'] or digest({'train':bank['train'],'validation':bank['validation']})!=bank['sha256']:
            raise ValueError('Case bank hash mismatch')
        validation=bank['validation']
        for c,l in validation:
            validate_reward_pair(c,l)
            if c['split']!='validation':raise ValueError('Diagnosis is validation-only')
        initial,initial_data=load_policy(path.parent/'initial.pt',device,backend.identity)
        if initial_data['config_sha256']!=data['config_sha256'] or initial_data['source']!=data['source']:
            raise ValueError('Initial/trained checkpoint mismatch')
        integrity=json.loads((path.parent/'integrity.json').read_text(encoding='utf-8'))
        identities.add(digest({'backend':data['backend'],'source':data['source'],
            'bank':data['case_bank_sha256'],'projection':data['projection_sha256'],
            'schedules':config['validation_schedules']}))
        policies.append((path,policy,initial,data,validation,integrity))
    if not policies or len(identities)!=1:raise ValueError('A shared validation bank, source, backend, projection and schedules are required')
    if len({x[3]['config']['run_id'] for x in policies})!=len(policies):raise ValueError('Duplicate policy run')
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    rows=[];reference=policies[0]
    def episodes(method,policy=None,run_id=None):
        schedules=[None] if method=='full_cache' else reference[3]['config']['validation_schedules']
        for schedule in schedules:
            for case,label in reference[4]:
                with torch.no_grad():
                    row,_,_=backend.run(case,schedule or 'fixed_448',method,policy,generate=True)
                if row.get('generation_skipped') or row['prediction_raw'] is None:raise ValueError('Generated validation answers required')
                rows.append({**row,'schedule_id':schedule,'training_run_id':run_id,
                    'em':strict_em(row['prediction_raw'],label),
                    'proxy_reward':proxy_reward(label,row['prefix_kept_positions']),
                    'reward_is_EM':True,'metric_scope':'development_validation'})
    for method in BASELINES+['full_cache']:episodes(method)
    for path,policy,initial,data,validation,integrity in policies:
        run_id=data['config']['run_id']
        episodes('untrained',initial,run_id);episodes('rl',policy,run_id)
    summaries=[]
    def mean(selected):return sum(r['em'] for r in selected)/len(selected)
    # Baselines/full cache are shared rows, evaluated once, not copied as independent observations.
    for method in BASELINES+['full_cache']:
        for schedule in ([None] if method=='full_cache' else reference[3]['config']['validation_schedules']):
            selected=[r for r in rows if r['method_id']==method and r['schedule_id']==schedule]
            summaries.append({'method':method,'training_run_id':None,'schedule':schedule,'episodes':len(selected),'em':mean(selected)})
    metrics=[]
    for path,policy,initial,data,validation,integrity in policies:
        run_id=data['config']['run_id']
        selected=[r for r in rows if r['training_run_id']==run_id and r['method_id']=='rl']
        untrained=[r for r in rows if r['training_run_id']==run_id and r['method_id']=='untrained']
        calibration=selected+untrained+[r for r in rows if r['method_id'] in BASELINES]
        rho=correlation(calibration)
        baseline_em=max(mean([r for r in rows if r['method_id']==m]) for m in BASELINES)
        for method in ['rl','untrained']:
            for schedule in data['config']['validation_schedules']:
                rs=[r for r in rows if r['method_id']==method and r['training_run_id']==run_id and r['schedule_id']==schedule]
                summaries.append({'method':method,'training_run_id':run_id,'schedule':schedule,'episodes':len(rs),'em':mean(rs)})
        m={'run_id':run_id,'scope':'CPU_fixture' if data['backend'].get('mock_NOT_LLM') else 'real_gpu_validation',
            'gpu_gate_pass':bool(data['backend'].get('gate_sha256')) and not data['backend'].get('mock_NOT_LLM',False),
            'full_cache_em':mean([r for r in rows if r['method_id']=='full_cache']),
            'groups_with_reward_variation':integrity['group_signal_fraction'],
            'finite_gradients':integrity['finite_gradients'],'frozen_llm':integrity['backend_weights_unchanged'] and integrity['backend_frozen_no_grads'],
            'query_policy_calls':integrity['query_policy_calls'],'training_generated_tokens':integrity['training_generated_tokens'],
            'validation_gain_vs_initial':mean(selected)-mean(untrained),
            'validation_gain_vs_baseline':mean(selected)-baseline_em,
            'proxy_validation_correlation_checked':True,'proxy_em_correlation':rho,
            'policy_only_proxy_em_correlation':correlation(selected)}
        metrics.append({**m,'assessment':assess_pilot(m)})
    write(output/'episodes.json',rows)
    result={'schema_version':VERSION,'scope':'development_validation_only','final_split_open':False,
        'independent_validation_cases':len(reference[4]),'episodes':len(rows),'baseline_rows_shared':True,
        'backend':backend.identity,'source':source_identity(),'case_bank_sha256':reference[3]['case_bank_sha256'],
        'checkpoints':[{'path':str(x[0].resolve()),'sha256':file_hash(x[0]),'run_id':x[3]['config']['run_id']} for x in policies],
        'rows':summaries,'pilot_metrics':metrics,
        'proxy_calibration_note':'Descriptive correlation over shared baseline, initial and learned prefix states; per-policy value also reported. Repeated cases are not IID samples.'}
    write(output/'summary.json',result)
    return result
