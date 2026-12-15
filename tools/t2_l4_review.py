"""Read-only independent audit of returned final predictions, scores and inference.

Exact primary p-values are recomputed with integer seed-level contrasts, avoiding
the native floating-point sign-flip implementation. The frozen interval routine
is reapplied to scores independently reconstructed from raw generated answers.
No model execution, cloud restart, case selection or hypothesis changes.
"""
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from itertools import product, zip_longest
import argparse
import gzip
import hashlib
import importlib.util
import json
import re
import os
import subprocess
import tarfile
import tempfile
import numpy as np

REPO = Path(__file__).resolve().parents[1]
PUBLIC = REPO / 'artifacts/l4_replication_20261214/closeout'


def load(p):
    return json.loads(p.read_text())


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read_gz(p):
    with gzip.open(p, 'rt') as f:
        return [json.loads(l) for l in f if l.strip()]


def rows_hash(rows):
    return 'sha256:' + hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def key(r):
    return (r['task_id'], r['case_id'], r['prompt_version'], r['method_id'],
            r['schedule_id'], r.get('checkpoint_slot', r.get('slot')))


def exact_primary(tensor, groups, contrasts):
    """Independent integer sign-flip and monotone Holm, using paired policy seeds."""
    tensor = np.asarray(tensor)
    if tensor.shape != (8, 192, 6, 4) or not np.isin(tensor, [0, 1]).all():
        raise ValueError('Complete binary [8,192,6,4] tensor required')
    gi = {g: i for i, g in enumerate(groups)}
    if len(gi) != 4 or len(contrasts) != 3:
        raise ValueError('The frozen family requires four groups and three contrasts')
    counts = tensor.sum(axis=(1, 2), dtype=np.int64)
    differences = np.stack([counts[:, gi[c['a']]] - counts[:, gi[c['b']]] for c in contrasts], axis=1)
    signs = np.asarray(list(product((-1, 1), repeat=8)), dtype=np.int64)
    extreme = (np.abs(signs @ differences) >= np.abs(differences.sum(axis=0))).sum(axis=0)
    pvalues = extreme / 256
    order = np.argsort(pvalues)
    adjusted = np.zeros(3)
    running = 0.0
    for rank, j in enumerate(order):
        running = max(running, (3 - rank) * pvalues[j])
        adjusted[j] = min(1.0, running)
    estimate = differences.sum(axis=0) / (8 * 192 * 6)
    return differences, extreme, pvalues, adjusted, estimate


def unpack(archive, target):
    """Reject non-file/directory entries and paths escaping this temporary review folder."""
    with tarfile.open(archive) as tar:
        for m in tar:
            destination = (target / m.name).resolve()
            if (not destination.is_relative_to(target.resolve()) or Path(m.name).is_absolute()
                    or not (m.isfile() or m.isdir())):
                raise ValueError('Unsafe review archive member')
        if hasattr(tarfile, 'data_filter'):
            tar.extractall(target, filter='data')
        else:
            tar.extractall(target)  # all paths/types were explicitly checked above


def fetch(folder):
    """Download the draft review asset for an already authorized collaborator."""
    import requests
    manifest = load(PUBLIC / 'publication_manifest.json')
    asset = manifest['scientific_review_archive']
    url = asset.get('api_url', '')
    if not url:
        raise ValueError('Raw scientific package sharing is pending owner approval; use --archive after an authorized local handoff')
    if re.fullmatch(r'https://api\.github\.com/repos/hennyi-yin/r1-kv-retention/releases/assets/[0-9]+', url) is None:
        raise ValueError('A verified repository release-asset API URL is required')
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / asset['name']
    if Path(asset['name']).name != asset['name']:
        raise ValueError('Invalid scientific package name')
    if target.exists():
        if target.stat().st_size != asset['bytes'] or sha(target) != asset['sha256']:
            raise ValueError('Existing download differs; choose a fresh download directory')
        return target
    session = requests.Session()
    session.headers.update({'Accept': 'application/octet-stream', 'User-Agent': 'T2-L4-scientific-review',
                            'X-GitHub-Api-Version': '2022-11-28'})
    token = os.environ.get('GH_TOKEN') or os.environ.get('GITHUB_TOKEN')
    if not token:
        result = subprocess.run(['git', 'credential', 'fill'], cwd=REPO,
            input='protocol=https\nhost=github.com\n\n', text=True, capture_output=True, timeout=20,
            env={**os.environ, 'GIT_TERMINAL_PROMPT': '0'})
        values = dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line)
        token = values.get('password')
    if token:
        session.headers['Authorization'] = 'Bearer ' + token
    # requests drops Authorization when a release asset redirects to another host.
    tmp = target.with_suffix(target.suffix + '.download')
    if tmp.exists():
        raise ValueError('Incomplete download retained; choose a fresh --download-dir')
    with session.get(url, stream=True, timeout=120) as response:
        if response.status_code != 200:
            raise RuntimeError(f'Review asset HTTP {response.status_code}; draft assets require repository collaborator access')
        with tmp.open('xb') as f:
            for block in response.iter_content(8 * 1024 * 1024):
                f.write(block)
    if tmp.stat().st_size != asset['bytes'] or sha(tmp) != asset['sha256']:
        raise ValueError('Downloaded scientific package differs from its frozen size/SHA')
    os.replace(tmp, target)
    return target


def verify(evidence):
    OUT = evidence / 'results/l4_replication_20261214'
    ART = evidence / 'artifacts/l4_replication_20261214'
    receipt = load(PUBLIC / 'final_acceptance.json')
    returned = load(PUBLIC / 'publication_manifest.json')
    if not __debug__:
        raise RuntimeError('Do not disable assertions in the review audit')
    assert receipt == load(OUT / 'acceptance.json') and receipt['pass']
    for name, field in [('run/results.jsonl', 'raw_predictions_sha256'),
                        ('scored.jsonl', 'scored_sha256'), ('analysis/analysis.json', 'analysis_sha256')]:
        assert sha(OUT / name) == receipt[field], name
    native = load(OUT / 'analysis/analysis.json')
    plan = load(ART / 'final_plan.json')
    auth = load(ART / 'authorization.json')
    assert sha(ART / 'authorization.json') == plan['cohort']['authorization']['sha256']
    assert plan['plan_id'] == receipt['plan_id'] == native['plan_id']
    assert plan == load(REPO / 'artifacts/l4_replication_20261214/final_plan.json')
    for name, expected in {**auth['immutable_parent_files'], **plan['sources']}.items():
        assert sha(REPO / name) == expected, name
    audit_sources = load(OUT / 'reproducibility/source_manifest.json')
    assert audit_sources['source_hashes'] == plan['sources']
    assert sha(OUT / 'reproducibility/source_delta.patch') == audit_sources['source_delta_sha256']
    assert sha(OUT / 'reproducibility/source_commits.bundle') == audit_sources['source_commits_bundle_sha256']
    training_indexes = {}
    for stage in ('main', 'ablation'):
        index_file = evidence / f'results/gcp_20261211/indexes/{stage}_index.json'
        assert sha(index_file) == receipt['training_indexes_unchanged'][
            f'/opt/r1/results/gcp_20261211/indexes/{stage}_index.json']
        assert load(index_file) == load(PUBLIC / f'{stage}_index.json')
        training_indexes.update({r['run_id']: r for r in load(index_file)['checkpoints']})
    for name in ('training_before.log', 'training_after.log'):
        assert (OUT / name).read_text().strip() == 'PASS after 1536'
    configs = list((OUT / 'run').glob('run_config_*.json'))
    assert len(configs) == 1
    config = load(configs[0])
    assert config['sources'] == plan['sources'] and config['precision'] == 'bf16'
    assert config['model_assets'] == plan['expected_model_assets']['assets']
    assert config['gpu'] == 'NVIDIA L4' and config['git']['commit'] == receipt['commit']
    assert not config['git']['dirty_tracked_sources'] and len(config['checkpoint_slots']) == 32
    for sid, s in plan['slots'].items():
        c = config['checkpoint_slots'][sid]
        assert s['checkpoint_sha256'] == c['checkpoint_sha256'] == training_indexes[s['run_id']]['checkpoint_sha256']
        assert (c['policy_seed'], c['group']) == (s['policy_seed'], s['group'])
    labels_list = read_gz(evidence / 'data/t3_supp_final/labels.jsonl.gz')
    inputs = read_gz(evidence / 'data/t3_supp_final/inputs.jsonl.gz')
    freeze = load(REPO / 'artifacts/t3_supp/freeze.json')['manifest']
    assert rows_hash(labels_list) == freeze['labels_hash']
    assert rows_hash(inputs) == freeze['inputs_hash']
    labels = {r['case_id']: r for r in labels_list}
    cases = plan['tasks']['synthetic_priority']['case_ids']
    assert len(labels) == len(cases) == 192 and set(labels) == set(cases)
    assert Counter(r['position_stratum'] for r in labels_list) == {'first': 64, 'middle': 64, 'last': 64}
    jobs = read_gz(ART / 'final_plan.jobs.jsonl.gz')
    assert rows_hash(jobs) == plan['matrix_hash'] and len(jobs) == 41664
    planned = {key(j): j for j in jobs}
    assert len(planned) == 41664
    seeds = plan['seeds']
    aspec = load(REPO / 'artifacts/t2_supp_20261210/analysis_spec.json')
    groups = aspec['groups']
    trajectories = list(plan['trajectories'])
    assert seeds == aspec['seeds'] and trajectories == aspec['trajectories']
    tensor = np.full((8, 192, 6, 4), -1, dtype=np.int8)
    si, ci, ti, gi = [{v: i for i, v in enumerate(values)} for values in (seeds, cases, trajectories, groups)]
    found, methods, correct, totals, attempts = set(), Counter(), Counter(), Counter(), Counter()
    prefix_retention = Counter()
    with (OUT / 'run/results.jsonl').open() as raw, (OUT / 'scored.jsonl').open() as scored:
        for a, b in zip_longest(raw, scored):
            assert a is not None and b is not None, 'Raw/scored length mismatch'
            r, s = json.loads(a), json.loads(b)
            k = key(r)
            assert k in planned and k not in found
            found.add(k)
            assert key(s) == k and r['status'] == s['status'] == 'ok'
            assert r['plan_id'] == s['plan_id'] == plan['plan_id']
            assert r['split'] == s['split'] == 'final'
            assert r['attempts'] == 1 and r['evictions_after_prefix'] == r['policy_calls_after_prefix'] == 0
            assert not r.get('pilot_substitute') and not r.get('privileged_labels_used')
            assert r['run_config_id'] == configs[0].name and r['code_commit'] == receipt['commit']
            l = labels[r['case_id']]
            assert l['context_hash'] == r['context_hash'] == s['context_hash']
            assert r['prediction_raw'] == s['prediction_raw']
            pred = r['prediction_raw'].strip()
            em = int(re.fullmatch(r'[0-9]{4}', pred) is not None and pred in l['gold_aliases'])
            assert s['exact_match'] == em and s['scorer_version'] == 't3-strict-code-v1'
            assert s['position_stratum'] == l['position_stratum']
            kept = set(r['prefix_kept_positions'])
            retained = all(p in kept for p in range(*l['evidence_token_span']))
            assert s['evidence_retained'] == retained
            method = r['method_id']
            name = method
            if r['checkpoint_slot']:
                slot = plan['slots'][r['checkpoint_slot']]
                assert r['checkpoint_sha256'] == slot['checkpoint_sha256']
                assert (r['training_stage'], r['training_setting'], r['policy_seed'], r['group']) == (
                    slot['stage'], slot['regime'], slot['policy_seed'], slot['group'])
                assert r['training_precision'] == 'bf16'
                assert r['checkpoint_id'] == config['checkpoint_slots'][r['checkpoint_slot']]['checkpoint_id']
                name = slot['group']
                tensor[si[r['policy_seed']], ci[r['case_id']], ti[r['schedule_id']], gi[name]] = em
            if r['schedule_id'] is not None:
                caps = plan['trajectories'][r['schedule_id']]
                trace = r['prefix_trace']
                resident, expected = 0, []
                for cap in caps:
                    resident = min(min(resident, cap) + 64, cap)
                    expected.append(resident)
                assert [x['capacity'] for x in trace] == caps
                assert [x['resident_tokens_after_append'] for x in trace] == expected
                prefix_retention[name] += retained
            methods[method] += 1
            correct[name] += em
            totals[name] += 1
            attempts[r['attempts']] += 1
    assert len(found) == len(planned) == 41664 and set(planned) == found
    assert methods == plan['jobs_by_method'] and (tensor >= 0).all()
    # Integer correct-answer counts per paired policy seed give exact randomization ties.
    contrasts = aspec['primary_contrasts']
    differences, extreme, pvalues, adjusted, estimate = exact_primary(tensor, groups, contrasts)
    stats_path = REPO / 'tools/t2_supp_stats.py'
    assert sha(stats_path) == aspec['statistics_driver_sha256']
    spec = importlib.util.spec_from_file_location('verified_frozen_stats', stats_path)
    stats = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stats)
    normative = stats.analyze(tensor, [labels[c]['position_stratum'] for c in cases])
    results = []
    for j, (declaration, n, frozen_result) in enumerate(zip(contrasts, native['holm_family'], normative['contrasts'])):
        assert declaration['name'] == n['name'] == frozen_result['name']
        assert abs(estimate[j] - n['estimate']) < 1e-12
        assert pvalues[j] == n['p'] and adjusted[j] == n['p_holm']
        assert abs(frozen_result['estimate'] - estimate[j]) < 1e-12
        assert frozen_result['p_two_sided_exact_signflip'] == pvalues[j]
        assert frozen_result['p_holm'] == adjusted[j]
        assert np.allclose(n['ci95'], frozen_result['ci95_crossed_seed_case'], atol=1e-12, rtol=0)
        support = bool(estimate[j] > 0 and adjusted[j] < aspec['alpha'])
        assert n['supported'] == support
        results.append({**declaration, 'difference_pp': float(estimate[j] * 100),
            'ci95_crossed_pp': (np.asarray(n['ci95']) * 100).tolist(),
            'exact_p': float(pvalues[j]), 'holm_p': float(adjusted[j]),
            'extreme_assignments_of_256': int(extreme[j]),
            'positive_seeds': int((differences[:, j] > 0).sum()),
            'negative_seeds': int((differences[:, j] < 0).sum()),
            'per_seed_correct_count_differences': differences[:, j].tolist(),
            'primary_claim_supported': support})
    rates = {name: {'correct': correct[name], 'episodes': totals[name],
                    'exact_match_percent': 100 * correct[name] / totals[name]} for name in totals}
    for name in groups:
        mean = sum(v['em'] for v in native['em'][name].values()) / 6
        assert abs(mean * 100 - rates[name]['exact_match_percent']) < 1e-10
        rates[name]['seed_sd_pp'] = float(np.std(tensor[:, :, :, gi[name]].mean(axis=(1, 2)), ddof=1) * 100)
    coverage = load(PUBLIC / 'coverage.json')
    assert coverage['pass'] and coverage['rows'] == coverage['jobs'] == 41664
    assert not any(coverage['failures'].values())
    stop = load(PUBLIC / 'execution_summary.json')
    assert stop['reported_shutdown_status'] == 'TERMINATED'
    report = {'status': 'INDEPENDENT_FINAL_REAUDIT_PASS',
        'verified_at_new_york': datetime.now(timezone.utc).astimezone(ZoneInfo('America/New_York')).isoformat(),
        'scope': 'Independent homogeneous L4 replication; original experiment and negative results remain separate.',
        'scientific_review_archive_sha256': returned['scientific_review_archive']['sha256'],
        'original_return_archive_sha256': returned['original_return_archive_sha256'],
        'raw_score_analysis_sha_verified': True, 'source_and_authorization_hashes_verified': True,
        'training_indexes_unchanged': True, 'training_guard': 'PASS before/after 1536',
        'raw_rows_rescored': len(found), 'rows_with_scoring_disagreement': 0,
        'all_jobs_unique_and_covered': True, 'all_32_checkpoint_pins_match_accepted_training': True,
        'all_prefix_capacity_and_residency_traces_match': True,
        'error_rows': 0, 'attempt_counts': dict(attempts), 'methods': dict(methods),
        'position_strata': dict(Counter(r['position_stratum'] for r in labels_list)),
        'policy_tensor': list(tensor.shape), 'descriptive_rates': rates, 'primary_comparisons': results,
        'primary_test': '256 exhaustive integer paired-seed sign assignments, two-sided; Holm family of 3.',
        'interval': 'Frozen 10000 paired crossed seed/case bootstrap; unadjusted approximate intervals, eight seeds.',
        'primary_claims_supported': all(r['primary_claim_supported'] for r in results),
        'shutdown_evidence': {'reported_status': stop['reported_shutdown_status'],
            'stopped_new_york': stop['stopped_new_york'], 'elapsed_hours': stop['elapsed_vm_hours'],
            'scope': 'Archived operational receipt; this CPU scientific audit does not query GCP.'},
        'errors_explained': {'inference': 0, 'coverage': 0, 'monitor': 'Transient IAP/SSH disconnect, recovered.',
            'expected_negative_guard': 'Native parent-plan preflight returns1 on purpose; recorded refusal, not an inference error.'}}
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    choice = ap.add_mutually_exclusive_group(required=True)
    choice.add_argument('--artifact-root', type=Path, help='Extracted scientific review package')
    choice.add_argument('--archive', type=Path, help='Scientific review .tgz; SHA is checked before extraction')
    choice.add_argument('--fetch', action='store_true', help='Fetch the companion draft asset using existing GitHub credentials')
    ap.add_argument('--download-dir', type=Path, default=REPO / 'results/l4_review_downloads')
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    if args.fetch:
        args.archive = fetch(args.download_dir)
    if args.archive:
        expected = load(PUBLIC / 'publication_manifest.json')['scientific_review_archive']['sha256']
        if sha(args.archive) != expected:
            raise ValueError('Scientific review package SHA mismatch')
        with tempfile.TemporaryDirectory(prefix='t2-l4-review-') as tmp:
            unpack(args.archive, Path(tmp))
            report = verify(Path(tmp))
        report['archive_transfer_sha_verified'] = True
    else:
        report = verify(args.artifact_root)
        report['archive_transfer_sha_verified'] = False
        report['archive_note'] = 'Extracted files were audited; no original package byte hash was checked in this invocation.'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'status': report['status'], 'rows': report['raw_rows_rescored'],
                      'scoring_disagreements': report['rows_with_scoring_disagreement'],
                      'output': str(args.output)}))


if __name__ == '__main__':
    main()
