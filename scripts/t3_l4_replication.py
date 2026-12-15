"""Versioned entry point for the owner-approved independent homogeneous L4 replication.

The native T3 runner, original reuse plan, frozen training matrix and statistics are
unchanged. This adapter gives every L4 checkpoint an exact pin in a distinct plan.
Every command verifies the authorization, immutable parents and full derived plan
before delegating to native execution/scoring/coverage/statistics.
"""
import argparse
import copy
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
_spec = importlib.util.spec_from_file_location('_l4_native_runner', Path(__file__).with_name('t3_supp_run.py'))
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)
from t3.common import ROOT, dump_json, git_state, load_json, obj_hash, sha256_file, write_jsonl

ART = ROOT / 'artifacts/l4_replication_20261214'
AUTH = ART / 'authorization.json'
AUTH_SHA = '07ffe7d05340c360fedb8293ff937e9f8e0c914ea0d39608597ebad0b98a5411'
PARENT = ROOT / 'artifacts/t3_supp/final_plan.json'
PLAN = ART / 'final_plan.json'
SCHEMA = 't3-independent-l4-replication-plan-v1'
BASE_IDENTITY = tuple(E.IDENTITY)
NATIVE_LOAD = E.load_plan
NATIVE_SOURCES = E.sources
E.SCHEMA = SCHEMA
E.IDENTITY = list(BASE_IDENTITY) + ['cohort']


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def authorization():
    require(sha256_file(AUTH) == AUTH_SHA, 'L4 authorization hash changed')
    a = load_json(AUTH)
    require(a['status'] == 'OWNER_APPROVED_BEFORE_FINAL_OUTCOMES', 'L4 scope not approved')
    require(a['budget_usd'] == 20 and a['max_vm_seconds'] == 61200, 'L4 budget authorization differs')
    for name, expected in {**a['immutable_parent_files'], **a['native_source_hashes']}.items():
        require(sha256_file(ROOT / name) == expected, 'Immutable parent/source changed: ' + name)
    require(len(a['checkpoint_bindings']) == 32, 'L4 authorization must hold 32 pins')
    return a


def sources():
    return dict(sorted({**NATIVE_SOURCES(),
                        'scripts/t3_l4_replication.py': sha256_file(Path(__file__))}.items()))


E.sources = sources


def expected_plan():
    a = authorization()
    parent = load_json(PARENT)
    require(parent['plan_id'] == a['parent_final_plan_id'], 'Wrong parent plan')
    require(parent['plan_id'] == obj_hash({k: parent.get(k) for k in BASE_IDENTITY}),
            'Parent identity mismatch')
    jobs = E.R.read_jsonl(E.R.jobs_path(PARENT))
    require(obj_hash(jobs) == parent['matrix_hash'] and len(jobs) == 41664, 'Parent jobs changed')
    p = copy.deepcopy(parent)
    bindings = {b['slot']: b for b in a['checkpoint_bindings']}
    require(set(bindings) == set(p['slots']) and len(bindings) == 32, 'L4 slots differ')
    for sid, slot in p['slots'].items():
        b = bindings[sid]
        require((slot['run_id'], slot['policy_seed'], slot['checkpoint_sha256']) ==
                (b['run_id'], b['seed'], b['expected_reused_checkpoint_sha256']), 'Parent slot changed: ' + sid)
        require(len(b['cloud_checkpoint_sha256']) == 64, 'Missing L4 pin: ' + sid)
        slot['checkpoint_sha256'] = b['cloud_checkpoint_sha256']
    p.update(schema=SCHEMA, sources=sources(), git=git_state(), cohort={
        'experiment_id': a['experiment_id'], 'origin': a['cohort_origin'],
        'authorization': E.R.binding(AUTH), 'parent_plan_id': parent['plan_id'],
        'parent_plan_sha256': sha256_file(PARENT), 'deviation': a['deviation'],
        'cohort_audit_sha256': a['cohort_audit_sha256'],
        'original_study_and_negative_results_preserved': True})
    p['plan_id'] = E.plan_identity(p)
    return p, jobs


def load_plan(path):
    # Runs for preflight/run/score/check/analyze, including after writing a plan.
    # Recomputing a tampered plan_id cannot evade the immutable authorization pins.
    expected, _ = expected_plan()
    supplied = load_json(path)
    require({k: v for k, v in supplied.items() if k != 'git'} ==
            {k: v for k, v in expected.items() if k != 'git'},
            'L4 plan differs from the authorized derivation')
    return NATIVE_LOAD(path)


E.load_plan = load_plan


def cmd_plan(args):
    p, jobs = expected_plan()
    require(not p['git']['dirty_tracked_sources'], 'Commit L4 sources before writing the plan')
    out = Path(args.output)
    require(not out.exists() and not E.R.jobs_path(out).exists(), 'Write L4 plans once to a fresh path')
    dump_json(out, p)
    write_jsonl(E.R.jobs_path(out), jobs)
    print(json.dumps({'plan_id': p['plan_id'], 'jobs': len(jobs), 'cohort': p['cohort']}))


def analyze(args):
    import t3_supp_analysis as A
    p, jobs = load_plan(args.plan)
    rows, configs = E.load_rows(args.scored, args.run_configs)
    native = A.E
    try:
        A.E = E
        result = A.analyze(p, jobs, rows, configs, *E.declared())
    finally:
        A.E = native
    result['cohort'] = p['cohort']
    result['cohort_scope_note'] = (
        'Independent homogeneous L4 replication. No checkpoint or outcome is pooled with the '
        'original experiment. Original/new seed labels denote seed IDs in the parent matrix, '
        'not reused original checkpoint files; all 32 policies here are L4 retrains.')
    folder = Path(args.output)
    dump_json(folder / 'analysis.json', result)
    (folder / 'tables.md').write_text(result['cohort_scope_note'] + '\n\n' + A.tables(result))
    # Optional figure generation is kept outside the GPU acceptance path.
    if args.figures:
        A.figures(result, folder)
    print(json.dumps({'plan_id': p['plan_id'], 'rows': result['rows'],
                      'cohort': p['cohort']['experiment_id'], 'output': str(folder)}))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('plan')
    p.add_argument('--output', default=str(PLAN))
    p.set_defaults(fn=cmd_plan)
    for name, fn in [('preflight', E.cmd_preflight), ('run', E.cmd_run)]:
        x = sub.add_parser(name)
        x.add_argument('--plan', required=True)
        x.add_argument('--index', action='append')
        x.add_argument('--checkpoint-root')
        x.add_argument('--output', required=name == 'run')
        x.set_defaults(fn=fn)
        if name == 'run':
            x.add_argument('--run-id')
            x.add_argument('--shard')
            x.add_argument('--limit', type=int)
            x.add_argument('--retries', type=int, default=0)
            x.add_argument('--log-every', type=int, default=250)
            x.add_argument('--allow-final', action='store_true')
    x = sub.add_parser('score')
    x.add_argument('--plan', required=True)
    x.add_argument('--results', nargs='+', required=True)
    x.add_argument('--output', required=True)
    x.set_defaults(fn=E.cmd_score)
    for name, fn in [('check', E.cmd_check), ('analyze', analyze)]:
        x = sub.add_parser(name)
        x.add_argument('--plan', required=True)
        x.add_argument('--scored', nargs='+', required=True)
        x.add_argument('--run-configs', nargs='+', required=True)
        x.add_argument('--output', required=True)
        if name == 'analyze':
            x.add_argument('--figures', action='store_true')
        x.set_defaults(fn=fn)
    args = ap.parse_args()
    args.fn(args)


if __name__ == '__main__':
    main()
