"""The global label shuffle must never be reported as a conditional increment test."""
import copy
import hashlib
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import t2_supp_report as R


def read(path): return json.loads((ROOT / path).read_text())


def test_saved_diagnostic_retains_199_replicates_and_withdraws_conditional_p():
    probe = read('artifacts/t2_supp_20261210/probe.json')
    null = probe['permutation_null']
    assert 'primary_auc_increment_p_mc' not in null
    assert null['conditional_increment_test'] is False
    assert len(null['replicates']) == null['repetitions'] == 199
    observed = probe['paired_differences']['auc']['full_minus_legacy']
    recomputed = (1 + sum(r['increment'] >= observed for r in null['replicates'])) / 200
    assert null['global_label_null_diagnostic_p_mc'] == recomputed == .005
    assert 'RMS/structure baseline' in null['null_scope']
    assert 'not a conditional incremental test' in probe['interpretation_limit']
    assert probe['metrics']['full']['auc'] == pytest.approx(.9789003110012752)


def test_numeric_payload_is_identical_to_recorded_original_execution():
    probe = read('artifacts/t2_supp_20261210/probe.json')
    correction = read('evidence/t2_supp_pvalue_20261211/correction.json')
    payload = {k: v for k, v in probe.items() if k not in
               ('permutation_null', 'interpretation_limit', 'interpretation_revision')} | {
                   'permutation_repetitions': probe['permutation_null']['repetitions'],
                   'permutation_full_auc_mean': probe['permutation_null']['full_auc_mean'],
                   'permutation_replicates': probe['permutation_null']['replicates']}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    assert digest == correction['numeric_payload_sha256']
    assert probe['interpretation_revision']['original_probe_sha256'] == correction['original_probe_sha256']


def test_report_explicitly_declares_scope_and_refuses_old_increment_label():
    probe = read('artifacts/t2_supp_20261210/probe.json')
    diagnostic = R.probe_diagnostic(probe)
    assert diagnostic['conditional_increment_test'] is False
    assert 'fixed training bank and fitted probes' in diagnostic['interval_scope']
    legacy = copy.deepcopy(probe)
    legacy['permutation_null']['primary_auc_increment_p_mc'] = .005
    with pytest.raises(ValueError, match='not an incremental test'):
        R.probe_diagnostic(legacy)
