"""CPU-only T2 closeout from committed light logs and the audited L4 final summary.

This checks the log/config/selection layer. It does not replace the recorded full
checkpoint/journal audit and never loads an LLM, selects a new policy or trains.
"""
import argparse
import csv
import hashlib
import json
import statistics as S
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from t2_training_analysis import load_run

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / 'artifacts/l4_replication_20261214'
GROUPS = ['fixed', 'episode_random', 'shock', 'projection_masked']


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def stats(values):
    values = list(values)
    return {'mean': S.mean(values), 'seed_sd': S.stdev(values), 'n_seeds': len(values)}


def csv_file(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def build(output, plot=True):
    auth = read(ART / 'authorization.json')
    analysis = read(ART / 'closeout/final_analysis.json')
    spec = read(ROOT / 'artifacts/t2_supp_20261210/analysis_spec.json')
    matrix = read(ROOT / 'artifacts/t2_supp_20261210/training_matrix.json')
    assert sha(ROOT / 'artifacts/t2_supp_20261210/training_matrix.json') == spec['training_matrix_sha256']
    assert len(analysis['seeds']) == 8 and len(auth['checkpoint_bindings']) == 32
    seeds = analysis['seeds']
    assert seeds == spec['seeds'] and list(analysis['trajectories']) == spec['trajectories']
    configs = {r['run_id']: r['config'] for r in matrix['jobs']}
    hashes = read(ART / 'training/input_hashes.json')
    assert len(hashes) == 160
    for name, expected in hashes.items():
        parts = Path(name).parts
        assert parts[:3] == ('results', 'gcp_20261211', 'runs') and len(parts) == 5
        assert sha(ART / 'training' / parts[3] / parts[4]) == expected, name
    by_group, runs, learning, validation = {}, [], [], []
    sources, case_banks, projection_hashes = set(), set(), set()
    for binding in auth['checkpoint_bindings']:
        rid = binding['run_id']
        folder = ART / 'training' / rid
        row, l, v = load_run(folder, configs[rid])
        group = 'projection_masked' if row['stage'] == 'ablation' else row['regime']
        assert row['seed'] == binding['seed'] and row['task'] == 'synthetic_priority'
        assert group in GROUPS and row['updates'] == 48
        row['group'] = group
        runs.append(row)
        by_group.setdefault(group, {})[row['seed']] = (row, l, v)
        learning.extend({'run_id': rid, 'group': group, 'seed': row['seed'], **r} for r in l)
        validation.extend({'run_id': rid, 'group': group, 'seed': row['seed'], **r} for r in v)
        m = read(folder / 'manifest.json')
        sources.add(json.dumps(m['source'], sort_keys=True))
        case_banks.add(m['case_bank_sha256'])
        projection_hashes.add(m['projection_sha256'])
    assert len(runs) == 32 and len(sources) == len(case_banks) == len(projection_hashes) == 1
    assert len({r['run_id'] for r in runs}) == 32
    assert all(set(by_group[g]) == set(seeds) for g in GROUPS)
    summaries, curves, final_seed = {}, {}, []
    for group in GROUPS:
        selected = [by_group[group][s][0] for s in seeds]
        summaries[group] = {metric: stats(r[metric] for r in selected) for metric in
            ['initial_validation', 'best_validation', 'final_validation', 'proxy_first8',
             'proxy_last8', 'signal_all', 'entropy_first8', 'entropy_last8', 'actual_occupancy']}
        summaries[group]['selected_updates'] = {str(s): by_group[group][s][0]['best_update'] for s in seeds}
        curves[group] = []
        for update in range(0, 49, 8):
            values = [next(v['score'] for v in by_group[group][s][2] if v['update'] == update) for s in seeds]
            curves[group].append({'update': update, **stats(values)})
        for seed in seeds:
            scores = {t: analysis['em'][group][t]['per_seed'][str(seed)] for t in analysis['trajectories']}
            final_seed.append({'group': group, 'seed': seed, 'six_trajectory_mean': S.mean(scores.values()), **scores})
        summaries[group]['final_em'] = stats(r['six_trajectory_mean'] for r in final_seed if r['group'] == group)
    primary = []
    for row in analysis['holm_family']:
        delta = summaries[row['a']]['final_em']['mean'] - summaries[row['b']]['final_em']['mean']
        assert abs(delta - row['estimate']) < 1e-12
        primary.append({'comparison': row['name'], 'effect_pp': 100 * row['estimate'],
                        'bootstrap_lower_pp': 100 * row['ci95'][0], 'bootstrap_upper_pp': 100 * row['ci95'][1],
                        'exact_p': row['p'], 'holm_p': row['p_holm'],
                        'supported': row['estimate'] > 0 and row['p_holm'] < spec['alpha']})
    report = {'schema': 't2-l4-closeout-v1', 'scope': 'Independent homogeneous L4 replication',
        'training_runs': 32, 'updates': sum(r['updates'] for r in runs),
        'rollouts': sum(r['rollouts'] for r in runs), 'train_context_bank_cases': 256,
        'validation_independent_cases': 24, 'validation_schedules': ['fixed_448', 'id_shock'],
        'validation_selection_rule': 'earliest trained maximum; initial excluded',
        'validation_is_final_evidence': False,
        'log_layer_verified': True, 'full_journal_audit_reexecuted_here': False,
        'source_snapshot_unique': True, 'shared_training_case_bank': True,
        'groups': summaries, 'validation_curves': curves, 'primary_comparisons': primary,
        'claims': analysis['claims'], 'plan_id': analysis['plan_id'],
        'input_sha256': {'authorization': sha(ART / 'authorization.json'),
                        'final_analysis': sha(ART / 'closeout/final_analysis.json'),
                        'training_input_hashes': sha(ART / 'training/input_hashes.json')}}
    assert report['updates'] == 1536 and report['rollouts'] == 49152
    output.mkdir(parents=True, exist_ok=True)
    (output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    csv_file(output / 'per_run.csv', sorted(runs, key=lambda r: (r['group'], r['seed'])))
    csv_file(output / 'learning.csv', learning)
    csv_file(output / 'validation.csv', validation)
    csv_file(output / 'final_per_seed.csv', final_seed)
    csv_file(output / 'primary_comparisons.csv', primary)
    if plot:
        figures(output, by_group, curves, primary)
    print(json.dumps({'runs': len(runs), 'updates': report['updates'], 'rollouts': report['rollouts'],
                      'output': str(output)}))
    return report


def figures(out, groups, curves, primary):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = ['#4077b5', '#d58b31', '#288a73', '#8c6bb1']
    labels = ['Fixed', 'Episode random', 'Shock', 'Shock (projection masked)']
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for group, color, label in zip(GROUPS, colors, labels):
        v = curves[group]
        x = [r['update'] for r in v]
        y, sd = [r['mean'] * 100 for r in v], [r['seed_sd'] * 100 for r in v]
        axes[0].plot(x, y, '-o', color=color, ms=3, label=label)
        axes[0].fill_between(x, np.asarray(y) - sd, np.asarray(y) + sd, color=color, alpha=.10)
        l = [groups[group][s][1] for s in groups[group]]
        mean = [S.mean(r[i]['proxy_reward_mean'] for r in l) for i in range(48)]
        axes[1].plot(range(1, 49), mean, color=color, label=label)
    axes[0].set(title='Checkpoint-selection validation', xlabel='Optimizer update',
                ylabel='Generated EM (%)', ylim=(0, 105))
    axes[0].legend(fontsize=8, frameon=False)
    axes[1].set(title='Training proxy, not answer EM', xlabel='Optimizer update', ylabel='Proxy reward', ylim=(0, 1))
    for ax in axes:
        ax.grid(axis='y', alpha=.2)
    fig.suptitle('L4 training diagnostics: eight policy seeds per group')
    fig.text(.5, .015, 'Validation: same 24 cases / two ID schedules, repeatedly used for selection. '
             'Shading is seed SD, not CI.\nProxy rewards across training-capacity distributions are not a common ranking metric.',
             ha='center', fontsize=8)
    fig.tight_layout(rect=(0, .09, 1, .93))
    fig.savefig(out / 'training_diagnostics.png', dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10.2, 4.1))
    for y, row in zip([2, 1, 0], primary):
        ax.errorbar(row['effect_pp'], y,
                    xerr=[[row['effect_pp'] - row['bootstrap_lower_pp']],
                          [row['bootstrap_upper_pp'] - row['effect_pp']]],
                    fmt='o', color='#4077b5', capsize=4, lw=1.8)
        ax.text(7, y, f"{row['effect_pp']:+.2f} pp; Holm p={row['holm_p']:.4f}", va='center', fontsize=9)
    ax.axvline(0, ls='--', lw=1, color='#777777')
    ax.set(yticks=[2, 1, 0], yticklabels=['Shock - fixed', 'Shock - episode random', 'Shock - projection masked'],
           xlabel='Difference in exact match (percentage points)', xlim=(-5.5, 13), ylim=(-.5, 2.5),
           title='L4 final: none of the three primary tests meets the declared criterion')
    ax.grid(axis='x', alpha=.2)
    fig.text(.5, .015, 'Intervals: unadjusted approximate 95% crossed seed/case bootstrap. '
             'Primary decisions use exact paired-seed sign-flip + Holm.\n'
             'Eight paired seeds; 192 cases; six equally weighted trajectories. Positive intervals do not override the primary test.',
             ha='center', fontsize=8)
    fig.tight_layout(rect=(0, .1, 1, 1))
    fig.savefig(out / 'primary_contrasts.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ART / 'report')
    parser.add_argument('--no-plot', action='store_true')
    args = parser.parse_args()
    build(args.output, plot=not args.no_plot)
