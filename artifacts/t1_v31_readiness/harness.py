"""T1-only BF16 profiling; never trains, evaluates final, or freezes T2 jobs."""
import argparse
import gc
import gzip
import json
import os
from pathlib import Path
import statistics

import torch

from t1.queue import execute, file_hash, write_atomic
from t1.runtime import forward
from t1_native import sources
from t2v3.policy import RetainerV3
from t2v3.rollout import validate_row
from t2v3_run import real_backend
from t3.baselines import block_scores
from t3.runtime import run_episode

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gate', required=True)
    p.add_argument('--model-dir', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--cases', type=int, default=3, choices=[1, 3])
    a = p.parse_args()
    os.environ.update(R1_DEVICE='cuda', R1_PRECISION='bf16')
    bank = ROOT/'artifacts/t3_taskp/data/validation/synp-v3-qwen3-nonthinking-code-cue'
    def load(name):
        with gzip.open(bank/name, 'rt', encoding='utf-8') as f:
            return [json.loads(line) for line in f]
    cases, labels = load('inputs.jsonl.gz')[:a.cases], load('labels.jsonl.gz')[:a.cases]
    assert all(c['split'] == 'validation' and c['case_id'] == l['case_id'] for c,l in zip(cases,labels))
    prior_path = ROOT/'artifacts/t3_taskp/position_prior.json'
    prior = json.loads(prior_path.read_text(encoding='utf-8'))
    snapshot = sources()
    provenance = {'core_sources': snapshot, 'harness_sha256': file_hash(__file__),
                  'gate_sha256': file_hash(a.gate), 'precision': 'bf16', 'policy_seed': 7917,
                  'inputs_sha256': file_hash(bank/'inputs.jsonl.gz'),
                  'labels_sha256': file_hash(bank/'labels.jsonl.gz'),
                  'prior_sha256': file_hash(prior_path), 'scope': 'untrained_T1_engineering_only'}
    backend = real_backend(a.gate, a.model_dir, 'bf16')
    torch.manual_seed(7917)
    policy = RetainerV3().cuda().eval()
    before = {k:v.detach().clone() for k,v in policy.state_dict().items()}
    methods = ['full_cache','sink_recent','k_norm','random','position_prior','oracle','rl']
    cells = [{'index': i, 'schedule': s, 'method': m, 'warmup': warm}
             for warm, indices in [(True,range(1)),(False,range(len(cases)))]
             for i in indices for s in ['early_drop','late_drop'] for m in methods]
    def callback(cell):
        c,l = cases[cell['index']],labels[cell['index']]
        method,s = cell['method'],cell['schedule']
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
        row = run_episode(backend.model,backend.tokenizer,c,s,method,
                          policy if method=='rl' else None,profile=True,forward_fn=forward,
                          block_scores=block_scores(method,l,prior))
        assert row['no_resurrection'] and row['policy_calls_after_prefix']==0 and row['evictions_after_prefix']==0
        result = {'cell':cell,'row':row,'policy_role':'seeded_untrained' if method=='rl' else None}
        if method=='rl' and not cell['warmup']:
            native,_,_ = backend.run(c,s,'rl',policy,generate=True,synchronized_timing=True)
            validate_row(native,c,s)
            assert native['prefix_kept_positions']==row['prefix_kept_positions']
            assert native['prediction_raw']==row['prediction_raw']
            proxy,_,_ = backend.run(c,s,'rl',policy,generate=False)
            validate_row(proxy,c,s,training=True)
            result.update(native=native,proxy=proxy,agreement=True)
        print(json.dumps({'case':c['case_id'],**cell}),flush=True)
        return result
    ledger,completion = execute(a.output,cells,provenance,callback,a.resume)
    assert completion['pass'], completion
    assert sources()==snapshot
    assert all(torch.equal(v,before[k]) for k,v in policy.state_dict().items())
    assert all(not p.requires_grad and p.grad is None for p in backend.model.parameters())
    measured = [json.loads((Path(a.output)/e['result_file']).read_text(encoding='utf-8'))
                for e in ledger['cells'].values() if not e['cell']['warmup']]
    summary = {'scope':'T1 engineering only; no learned-policy accuracy claims',
               'completion':completion,'measured':len(measured),'warmup':len(cells)-len(measured),
               'optimizer_steps':0,'policy_unchanged':True,'frozen_llm':True,
               'paired_native_checks':sum(r.get('agreement',False) for r in measured),
               'final_split_open':False,'methods':{}}
    for method in methods:
        rows = [r['row'] for r in measured if r['cell']['method']==method]
        summary['methods'][method] = {
            'episodes':len(rows),
            'median_total_ms':statistics.median(r['timings_ms']['total'] for r in rows),
            'median_policy_ms':statistics.median(r['timings_ms']['policy'] for r in rows),
            'median_compaction_ms':statistics.median(r['timings_ms']['compaction'] for r in rows),
            'max_resident_kv_bytes':max(r['peak_resident_kv_bytes'] for r in rows),
            'max_gpu_allocated_bytes':max(r['peak_gpu_allocated_bytes'] for r in rows),
            'max_gpu_incremental_bytes':max(r['peak_gpu_allocated_bytes']-r['base_gpu_allocated_bytes'] for r in rows),
            'max_gpu_reserved_bytes':max(r['peak_gpu_reserved_bytes'] for r in rows)}
    write_atomic(Path(a.output)/'summary.json',summary)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    main()
