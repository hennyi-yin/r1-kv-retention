"""T2 consumes T3's published train/validation; no final split is materialized."""
import copy
import json
import os
from pathlib import Path
import shutil
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from t2v3 import data
from t2v3.contract import matrix,source_identity
from t2v3.task_adapter import make_case,validate_reward_pair,proxy_reward


@pytest.fixture(scope='module')
def tok():
    path=os.environ.get('R1_TOKENIZER_DIR')
    if not path or not Path(path).is_dir():pytest.skip('Local pinned tokenizer required; no downloads')
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(path,local_files_only=True)


def test_T2_bank_is_exactly_T3_published_data_and_reward_stays_equal_weight(tok):
    config={**matrix('main')[0],'train_pool_size':4,'validation_cases':3}
    bank,val,sha=data.make_bank(tok,config)
    assert len(bank)==4 and len(val)==3 and len(sha)==64
    for split,pairs in [('train',bank),('validation',val)]:
        assert pairs==[make_case(tok,'synthetic_priority',split,i) for i in range(len(pairs))]
    label=bank[0][1]
    assert proxy_reward(label,range(*label['askable_spans'][0]))==1/8
    modified=copy.deepcopy(label);modified['askable_weights']=[1/8]*8
    # Auxiliary weighted diagnostics never silently choose a new training reward.
    assert proxy_reward(modified,range(*label['askable_spans'][0]))==1/8
    provenance=data.data_provenance(config)
    assert provenance['origin']=='T3_TaskP_published_bank' and len(provenance['files'])==7
    assert all('/final/' not in path for path in provenance['files'])


def test_corrupted_published_manifest_is_rejected(tok,tmp_path,monkeypatch):
    shutil.copytree(data.ART,tmp_path/'artifact')
    monkeypatch.setattr(data,'ART',tmp_path/'artifact')
    decision=json.loads((data.ART/'decisions.json').read_text())
    path=data.ART/'data/validation'/decision['prompt_version']/'manifest.json'
    manifest=json.loads(path.read_text());manifest['inputs_hash']='sha256:'+'0'*64;path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='hash or count'):data.published_split(tok,'validation',2)


def test_nan_auxiliary_weights_and_forged_gold_are_rejected_by_real_validator(tok):
    c,l=make_case(tok,'synthetic_priority','validation',2)
    l=copy.deepcopy(l);l['askable_weights'][0]=float('nan')
    with pytest.raises(ValueError):validate_reward_pair(c,l)
    c,l=make_case(tok,'synthetic_priority','validation',2)
    with pytest.raises(ValueError):validate_reward_pair(c,{**l,'gold_aliases':['0000']})
    with pytest.raises(ValueError):validate_reward_pair({**c,'query_ids':[]},l)
    with pytest.raises(ValueError):validate_reward_pair({**c,'decode':{**c['decode'],'strategy':'sample'}},l)


def test_source_identity_binds_current_T1_T3_dependencies():
    from t1_native import sources
    from t3.common import source_hashes
    assert source_identity()==sources()
    assert 'scripts/t3_taskp.py' in source_identity()
    assert 'scripts/t1/queue.py' in source_hashes()
