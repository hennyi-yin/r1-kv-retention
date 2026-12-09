"""Reject corrupted/untrusted restores without overwriting local data."""
import gzip
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import t1_delivery as D


def bundle(tmp_path,monkeypatch,names=None):
    monkeypatch.setattr(D,'ROOT',tmp_path/'repo')
    archives=tmp_path/'archives';archives.mkdir()
    delivery=tmp_path/'delivery';delivery.mkdir()
    names=names or ['results/reference/value.txt']
    path=archives/'payload.zip';inventory={}
    with zipfile.ZipFile(path,'w') as z:
        for name in names:
            z.writestr(name,b'audited data')
            inventory[name]={'bytes':12,'sha256':hashlib.sha256(b'audited data').hexdigest()}
    with gzip.open(delivery/'inventory.gz','wt',encoding='utf-8') as f:json.dump(inventory,f)
    return {'name':path.name,'bytes':path.stat().st_size,'sha256':D.sha(path),'inventory':'inventory.gz'},archives,delivery


def test_verified_restore_and_existing_identical_file(tmp_path,monkeypatch):
    asset,archives,delivery=bundle(tmp_path,monkeypatch)
    assert D.archive_verify(asset,archives,delivery,True)==1
    assert (D.ROOT/'results/reference/value.txt').read_bytes()==b'audited data'
    assert D.archive_verify(asset,archives,delivery,True)==1


def test_restore_refuses_different_local_file(tmp_path,monkeypatch):
    asset,archives,delivery=bundle(tmp_path,monkeypatch)
    target=D.ROOT/'results/reference/value.txt';target.parent.mkdir(parents=True);target.write_bytes(b'local edits')
    with pytest.raises(ValueError,match='overwrite'):D.archive_verify(asset,archives,delivery,True)
    assert target.read_bytes()==b'local edits'


@pytest.mark.parametrize('name',['../escape','/absolute','results/../../escape','results\\bad','scripts/injected.py'])
def test_restore_rejects_escape_paths(tmp_path,monkeypatch,name):
    asset,archives,delivery=bundle(tmp_path,monkeypatch,[name])
    with pytest.raises(ValueError,match='Unsafe archive'):D.safe_target(name)
    # Windows zipfile may normalize backslashes before the inventory comparison.
    with pytest.raises(ValueError,match='Unsafe archive|entry mismatch'):D.archive_verify(asset,archives,delivery,True)
    assert not (tmp_path/'escape').exists()


def test_archive_hash_corruption_is_rejected(tmp_path,monkeypatch):
    asset,archives,delivery=bundle(tmp_path,monkeypatch)
    path=archives/asset['name'];path.write_bytes(path.read_bytes()+b'corrupt')
    with pytest.raises(ValueError,match='hash/size'):D.archive_verify(asset,archives,delivery,True)
    assert not D.ROOT.exists()


def test_duplicate_archive_entry_is_rejected(tmp_path,monkeypatch):
    with pytest.warns(UserWarning,match='Duplicate'):
        asset,archives,delivery=bundle(tmp_path,monkeypatch,['results/value','results/value'])
    with pytest.raises(ValueError,match='entry mismatch'):D.archive_verify(asset,archives,delivery,True)
