"""Offline integrity audit of the T1 BF16 engineering evidence; no model load."""
import argparse
import json
from pathlib import Path

from t1.queue import file_hash
from t1_native import sources
from t2.protocol import digest
from t2v3.contract import matrix

ROOT = Path(__file__).resolve().parents[1]


def verify(folder):
    folder = Path(folder)
    def read(path):
        return json.loads(path.read_text(encoding='utf-8'))
    inventory = read(folder/'inventory.json')
    actual = {p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file()}
    if actual != set(inventory) | {'inventory.json'}:
        raise ValueError('Evidence file inventory mismatch')
    for name, expected in inventory.items():
        path = (folder/name).resolve()
        if not path.is_relative_to(folder.resolve()) or file_hash(path) != expected:
            raise ValueError('Evidence hash mismatch: '+name)
    gate = read(folder/'gate/gate.json')
    if not gate['pass'] or not gate['target_precision_numerics_pass'] or gate['provenance']['precision'] != 'bf16':
        raise ValueError('Actual BF16 gate required')
    if gate['provenance']['source_hashes'] != sources():
        raise ValueError('Current core source differs from evidence')
    harness = file_hash(ROOT/'scripts/t1_v31_readiness.py')
    if file_hash(folder/'harness.py') != harness:
        raise ValueError('Current harness differs from evidence')
    measured = {}
    for study in ['profile','reference']:
        ledger = read(folder/study/'manifest.json')
        provenance = ledger['identity']['provenance']
        if (provenance['core_sources'] != sources() or provenance['harness_sha256'] != harness
                or provenance['gate_sha256'] != file_hash(folder/'gate/gate.json')):
            raise ValueError('Queue provenance mismatch')
        bank = ROOT/'artifacts/t3_taskp/data/validation/synp-v3-qwen3-nonthinking-code-cue'
        for key,path in [('inputs_sha256',bank/'inputs.jsonl.gz'),('labels_sha256',bank/'labels.jsonl.gz'),
                         ('prior_sha256',ROOT/'artifacts/t3_taskp/position_prior.json')]:
            if provenance[key] != file_hash(path):
                raise ValueError('Published data/prior differs from evidence')
        measured[study] = {}
        cells = list(ledger['cells'].values())
        if ledger['identity']['ordered_cells_sha256'] != digest([e['cell'] for e in cells]):
            raise ValueError('Queue matrix mismatch')
        for e in cells:
            result_path = folder/study/e['result_file']
            if e['status'] != 'success' or file_hash(result_path) != e['result_sha256']:
                raise ValueError('Incomplete or modified queue result')
            r = read(result_path)
            if r['cell'] != e['cell'] or r['row']['split'] != 'validation':
                raise ValueError('Result cell/split mismatch')
            if not e['cell']['warmup']:
                key = tuple(e['cell'][k] for k in ['index','schedule','method'])
                measured[study][key] = r['row']
                if e['cell']['method'] == 'rl':
                    from t2v3.rollout import validate_row
                    import gzip
                    with gzip.open(bank/'inputs.jsonl.gz','rt',encoding='utf-8') as f:
                        case = [json.loads(line) for line in f][e['cell']['index']]
                    validate_row(r['native'],case,e['cell']['schedule'])
                    validate_row(r['proxy'],case,e['cell']['schedule'],training=True)
                    for field in ['prefix_kept_positions','prediction_raw']:
                        if r['native'][field] != r['row'][field]:
                            raise ValueError('Native interface disagreement')
        summary = read(folder/study/'summary.json')
        if (summary['optimizer_steps'] != 0 or not summary['policy_unchanged']
                or not summary['frozen_llm'] or summary['final_split_open']):
            raise ValueError('Engineering scope mismatch')
    for key,row in measured['reference'].items():
        for field in ['prefix_kept_positions','generated_token_ids','prediction_raw']:
            if row[field] != measured['profile'][key][field]:
                raise ValueError('Independent reference mismatch')
    queue = read(folder/'queue.json')
    configs = {c['run_id']:c for stage in ['pilot','main','ablation','control'] for c in matrix(stage)}
    if len(queue['jobs']) != len(configs) or {j['run_id'] for j in queue['jobs']} != set(configs):
        raise ValueError('Training handoff matrix mismatch')
    for job in queue['jobs']:
        path = ROOT/f"configs/t2/v3_bf16/{job['run_id']}.json"
        if (job['status'] != 'not_started' or job['config_sha256'] != digest(configs[job['run_id']])
                or job['config_file_sha256'] != file_hash(path) or read(path) != configs[job['run_id']]):
            raise ValueError('Training configuration changed')
    return {'pass':True,'inventory_files':len(inventory),'profile_measured':len(measured['profile']),
            'independent_reference_matches':len(measured['reference']),'training_candidates':len(configs)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', default=str(ROOT/'artifacts/t1_v31_readiness'))
    print(json.dumps(verify(parser.parse_args().evidence),indent=2))
