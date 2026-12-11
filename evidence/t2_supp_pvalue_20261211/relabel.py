"""Metadata-only correction against an immutable prior commit; never fits or extracts."""
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / 'artifacts/t2_supp_20261210'
EVIDENCE = Path(__file__).resolve().parent
PARENT = '209e5531fa7e8f687214d13c40dc68c8bb771e53'

def sha(data): return hashlib.sha256(data).hexdigest()
def old_bytes(path): return subprocess.check_output(['git', 'show', PARENT + ':' + path], cwd=ROOT)
def dump(path, value): path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

def numeric_payload(probe):
    return {k: v for k, v in probe.items() if k not in
            ('permutation_null', 'interpretation_limit', 'interpretation_revision')} | {
                'permutation_repetitions': probe['permutation_null']['repetitions'],
                'permutation_full_auc_mean': probe['permutation_null']['full_auc_mean'],
                'permutation_replicates': probe['permutation_null']['replicates']}

if __name__ == '__main__':
    raw = old_bytes('artifacts/t2_supp_20261210/probe.json')
    original = json.loads(raw)
    probe = json.loads(raw)
    null = probe['permutation_null']
    previous = null.pop('primary_auc_increment_p_mc')
    tail_count = sum(r['increment'] >= probe['paired_differences']['auc']['full_minus_legacy'] for r in null['replicates'])
    assert len(null['replicates']) == null['repetitions'] == 199
    assert previous == (1 + tail_count) / (1 + null['repetitions']) == 0.005
    null.update(global_label_null_diagnostic_p_mc=previous,
                statistic='full_minus_legacy_mean_context_auc',
                null_scope='Both-split within-context label shuffles destroy all feature-label association, including the RMS/structure baseline relationship.',
                conditional_increment_test=False)
    probe['interpretation_limit'] = 'Observed AUC differences and context-bootstrap intervals are descriptive, conditional on the fixed training bank and fitted probes. The global label-null diagnostic is not a conditional incremental test beyond RMS/structure. Decodability does not establish RL use or improved EM.'
    probe['interpretation_revision'] = {
        'date': '2026-12-11', 'parent_commit': PARENT, 'original_probe_sha256': sha(raw),
        'scope': 'Metadata relabel only; original execution driver_sha256 retained, no extraction or probe refit.',
        'relabel_driver_sha256': sha(Path(__file__).read_bytes()),
        'withdrawn_interpretation': 'Calibrated conditional incremental significance beyond RMS/structure.'}
    assert numeric_payload(original) == numeric_payload(probe)
    numeric = sha(json.dumps(numeric_payload(original), sort_keys=True, separators=(',', ':')).encode())
    dump(ART / 'probe.json', probe)
    original_receipt = old_bytes('evidence/t2_supp_20261210/receipt.json')
    (EVIDENCE / 'receipt_before_relabel.json').write_bytes(original_receipt)
    check = {'schema': 't2-probe-interpretation-correction-v1', 'date': '2026-12-11',
             'parent_commit': PARENT, 'original_probe_sha256': sha(raw),
             'corrected_probe_sha256': sha((ART / 'probe.json').read_bytes()),
             'original_receipt_sha256': sha(original_receipt), 'numeric_payload_sha256': numeric,
             'all_original_numeric_records_unchanged': True, 'label_permutation_replicates': 199,
             'global_label_null_diagnostic_p_mc': previous, 'conditional_increment_test': False,
             'diagnostic_tail_exceedances': tail_count,
             'feature_npz_sha256': sha((ART / 'probe_features.npz').read_bytes()),
             'probe_driver_changed_for_future_labels_only': True,
             'no_probe_refit_or_extraction': True, 'new_training_started_here': False,
             'supplementary_final_accessed_here': False}
    dump(EVIDENCE / 'correction.json', check)
    print(json.dumps(check, indent=2))
