"""CPU checks for statistical units, safe review input and the published log layer."""
import copy
import importlib.util
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import t2_l4_review as R
import t2_l4_report as P


def binary_fixture():
    # Regression counts from the independently audited seed-level differences;
    # cases/trajectories are not used as extra sign-flip units.
    d = np.array([[34, 17, -23], [31, 55, 55], [26, 15, 60], [-15, 67, -82],
                  [43, 32, 36], [46, 1, 42], [2, -22, 7], [-2, 21, 16]])
    x = np.zeros((8, 192 * 6, 4), dtype=np.int8)
    for seed in range(8):
        counts = [600 - d[seed, 0], 600 - d[seed, 1], 600, 600 - d[seed, 2]]
        for group, count in enumerate(counts):
            x[seed, :count, group] = 1
    return x.reshape(8, 192, 6, 4)


def test_exact_pvalues_and_monotone_holm_keep_eight_seed_units():
    spec = R.load(ROOT / 'artifacts/t2_supp_20261210/analysis_spec.json')
    d, extreme, p, adjusted, effect = R.exact_primary(binary_fixture(), spec['groups'], spec['primary_contrasts'])
    assert d.shape == (8, 3)
    assert list(extreme) == [14, 18, 112]
    np.testing.assert_array_equal(p, [14 / 256, 18 / 256, 112 / 256])
    np.testing.assert_array_equal(adjusted, [42 / 256, 42 / 256, 112 / 256])
    np.testing.assert_allclose(effect * 100, [1.7903645833333333, 2.018229166666667, 1.2044270833333335])
    assert not (adjusted < .05).any()


@pytest.mark.parametrize('bad', ['missing_seed', 'nonbinary', 'nan'])
def test_incomplete_or_nonbinary_tensor_is_not_accepted(bad):
    x = binary_fixture().astype(float)
    if bad == 'missing_seed':
        x = x[:7]
    else:
        x[0, 0, 0, 0] = .5 if bad == 'nonbinary' else np.nan
    spec = R.load(ROOT / 'artifacts/t2_supp_20261210/analysis_spec.json')
    with pytest.raises(ValueError, match='Complete binary'):
        R.exact_primary(x, spec['groups'], spec['primary_contrasts'])


@pytest.mark.parametrize('name,kind', [('../escape', 'file'), ('/escape', 'file'), ('link', 'symlink')])
def test_review_package_cannot_escape_or_introduce_links(tmp_path, name, kind):
    archive = tmp_path / 'bad.tar'
    with tarfile.open(archive, 'w') as t:
        m = tarfile.TarInfo(name)
        if kind == 'symlink':
            m.type, m.linkname = tarfile.SYMTYPE, '/tmp/other'
            t.addfile(m)
        else:
            m.size = 1
            t.addfile(m, io.BytesIO(b'x'))
    target = tmp_path / 'extract'
    target.mkdir()
    with pytest.raises(ValueError, match='Unsafe'):
        R.unpack(archive, target)


def test_valid_plain_review_members_extract(tmp_path):
    archive = tmp_path / 'good.tar'
    with tarfile.open(archive, 'w') as t:
        m = tarfile.TarInfo('results/receipt.json')
        data = b'{"pass":true}'
        m.size = len(data)
        t.addfile(m, io.BytesIO(data))
    target = tmp_path / 'extract'
    target.mkdir()
    R.unpack(archive, target)
    assert json.loads((target / 'results/receipt.json').read_text())['pass']


def test_light_training_report_reproduces_frozen_counts_selection_and_final(tmp_path):
    result = P.build(tmp_path, plot=False)
    assert (result['training_runs'], result['updates'], result['rollouts']) == (32, 1536, 49152)
    assert result['log_layer_verified'] and not result['full_journal_audit_reexecuted_here']
    assert not result['validation_is_final_evidence']
    assert all(g['best_validation']['n_seeds'] == 8 for g in result['groups'].values())
    assert all(set(g['selected_updates'].values()) <= {8, 16, 24, 32, 40, 48} for g in result['groups'].values())
    assert [r['supported'] for r in result['primary_comparisons']] == [False, False, False]
    np.testing.assert_allclose(result['groups']['shock']['final_em']['mean'], 7984 / 9216)


def test_executed_training_and_parent_source_bytes_remain_unchanged():
    auth = R.load(P.ART / 'authorization.json')
    plan = R.load(P.ART / 'final_plan.json')
    for name, expected in {**auth['immutable_parent_files'], **plan['sources']}.items():
        assert R.sha(ROOT / name) == expected, name


def test_fetch_rejects_unexpected_credential_destination(tmp_path, monkeypatch):
    monkeypatch.setattr(R, 'load', lambda _: {'scientific_review_archive': {
        'api_url': 'https://example.com/releases/assets/1'}})
    with pytest.raises(ValueError, match='repository release-asset'):
        R.fetch(tmp_path)


def test_unshared_raw_package_fails_before_authentication(tmp_path, monkeypatch):
    monkeypatch.setattr(R, 'load', lambda _: {'scientific_review_archive': {}})
    with pytest.raises(ValueError, match='pending owner approval'):
        R.fetch(tmp_path)


def test_fetch_accepts_verified_cache_without_network_and_preserves_wrong_file(tmp_path, monkeypatch):
    p = tmp_path / 'review.tgz'
    p.write_bytes(b'cached review')
    metadata = {'api_url': 'https://api.github.com/repos/hennyi-yin/r1-kv-retention/releases/assets/1',
                'name': p.name, 'sha256': R.sha(p), 'bytes': p.stat().st_size}
    monkeypatch.setattr(R, 'load', lambda _: {'scientific_review_archive': metadata})
    assert R.fetch(tmp_path) == p
    p.write_bytes(b'different data')
    with pytest.raises(ValueError, match='Existing download differs'):
        R.fetch(tmp_path)
    assert p.read_bytes() == b'different data'
