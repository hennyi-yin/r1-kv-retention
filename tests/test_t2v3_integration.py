"""Versioned CPU fixture tests, never real Qwen quality evidence."""
import copy
import json
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from t2.protocol import digest
from t3.common import context_hash
from t2v3 import training
from t2v3.contract import matrix
from t2v3.cpu_backend import CPUFixture,FixtureCache,fixture_forward
from t2v3.handoff import audit
from t2v3.runtime import Backend


class Tokenizer:
    eos_token_id=9
    def decode(self,ids,**kwargs):return ''.join('0427' if t==1 else '' for t in ids)


def case(i=0,split='train'):
    prefix=[11+i]+[(j*13)%800+30 for j in range(1023)]
    c={'case_id':f'cpu-{split}-{i}','task_id':'synthetic_priority','split':split,
       'prefix_ids':prefix,'query_ids':[9901]*80,'prompt_version':'CPU_fixture_NOT_QWEN',
       'decode':{'strategy':'greedy','max_new_tokens':12,'stop_token_ids':[9]}}
    spans=[[16*b+8,16*b+12] for b in range(4,60,7)]
    kinds=['noise']*64
    for a,b in spans:kinds[a//16]='active'
    l={'case_id':c['case_id'],'task_id':c['task_id'],'split':split,'prompt_version':c['prompt_version'],
       'context_hash':context_hash(prefix),'gold_aliases':['0427'],'evidence_token_span':spans[0],
       'askable_spans':spans,'block_kinds':kinds}
    return c,l


@pytest.fixture(autouse=True)
def single_thread():
    old=torch.get_num_threads();torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.fixture
def fixture_bank(monkeypatch):
    def bank(tok,config):
        train=[case(i) for i in range(config['train_pool_size'])]
        val=[case(i+20,'validation') for i in range(config['validation_cases'])]
        return train,val,digest({'train':train,'validation':val})
    monkeypatch.setattr(training,'make_bank',bank)


def test_proxy_runner_never_forwards_query_and_future_query_cannot_change_features():
    backend=CPUFixture(Tokenizer());calls=[]
    def visible(model,ids,cache,old,new):
        calls.append(new.tolist())
        assert int(new[-1])<1024  # any question or generation forward is a failure
        return fixture_forward(model,ids,cache,old,new)
    backend.forward_fn=visible
    torch.manual_seed(3);p=training.new_policy(matrix('cpu')[0],'cpu')
    c,_=case()
    left=backend.run(c,'early_drop','rl',p,generate=False,detailed=True)[0]
    right=backend.run({**c,'query_ids':[123456]*120},'early_drop','rl',p,generate=False,detailed=True)[0]
    assert len(calls)==32  # 16 prefix chunks twice
    assert left['prediction_raw'] is None and left['generated_tokens']==0
    assert left['query_policy_calls']==left['query_evictions']==0
    assert left['prefix_kept_positions']==right['prefix_kept_positions']
    assert [e['features'] for e in left['action_events']]==[e['features'] for e in right['action_events']]
    assert all(t['resident_tokens_after_append']<=t['capacity'] for t in left['prefix_trace'])


def test_atomic_group_resume_matches_whole_run_and_loads_in_T1_T3(tmp_path,fixture_bank,monkeypatch):
    config=matrix('cpu')[0]
    partial=training.train(config,CPUFixture(Tokenizer()),tmp_path/'resumed',max_updates=1)
    assert partial['completed_updates']==1 and not partial['complete'] and not partial['real_model']
    (tmp_path/'resumed/updates/u000002.pt.tmp').write_text('interrupted')
    resumed=training.train(config,CPUFixture(Tokenizer()),tmp_path/'resumed',resume=True)
    whole=training.train(config,CPUFixture(Tokenizer()),tmp_path/'whole')
    assert resumed['pass'] and whole['pass'] and not whole['real_model']
    p1,d1=training.load_policy(tmp_path/'resumed/final.pt')
    p2,d2=training.load_policy(tmp_path/'whole/final.pt')
    assert all(torch.equal(v,p2.state_dict()[k]) for k,v in p1.state_dict().items())
    assert torch.equal(d1['action_rng_state'],d2['action_rng_state'])
    groups=[json.loads(s) for s in (tmp_path/'resumed/groups.jsonl').read_text().splitlines()]
    rows=[json.loads(s) for s in (tmp_path/'resumed/episodes.jsonl').read_text().splitlines()]
    assert len(groups)==8 and len(rows)==32
    assert [r['episode_index'] for r in rows]==list(range(32))
    for g in groups:
        r=[r for r in rows if r['group_index']==g['group_index']]
        assert len(r)==4 and len({(x['case_id'],x['schedule_id']) for x in r})==1
        assert [x['reward'] for x in r]==g['rewards']
        assert sum(g['advantages'])==pytest.approx(0,abs=1e-6)
    assert all(r['generation_skipped'] and r['generated_tokens']==0 and not r['reward_is_EM'] for r in rows)
    assert resumed['backend_weights_unchanged'] and resumed['projection_unchanged']
    with pytest.raises(ValueError,match='provenance'):
        training.train({**config,'learning_rate':.01},CPUFixture(Tokenizer()),tmp_path/'resumed',resume=True)
    from t3.policy import load_checkpoint
    from t1.policies import load_checkpoint as load_t1
    a,info=load_checkpoint(tmp_path/'resumed/best.pt','cpu')
    b,info1=load_t1(tmp_path/'resumed/best.pt','fp32','cpu')
    assert info['schema']=='t2-t3-prefix-v3' and info['stage']=='cpu'
    assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
    with pytest.raises(ValueError,match='precision'):load_t1(tmp_path/'resumed/best.pt','fp16','cpu')
    # Both runners use the same vectorized eviction, independent of their query chunking.
    import t3.runtime as rt
    monkeypatch.setattr(rt,'DynamicCache',FixtureCache)
    backend=CPUFixture(Tokenizer());c,_=case(20,'validation')
    observed_grad=[]
    hook=a.register_forward_pre_hook(lambda *_:observed_grad.append(torch.is_grad_enabled()))
    left=backend.run(c,'late_drop','rl',a)[0]
    right=rt.run_episode(backend.model,backend.tokenizer,c,'late_drop','rl',a,forward_fn=fixture_forward)
    assert left['prefix_kept_positions']==right['prefix_kept_positions']
    assert left['prediction_raw']==right['prediction_raw']
    assert left['context_hash']==right['context_hash']
    hook.remove()
    assert observed_grad and not any(observed_grad)
    for method in ['random','sink_recent','k_norm']:
        left=backend.run(c,'early_drop',method)[0]
        right=rt.run_episode(backend.model,backend.tokenizer,c,'early_drop',method,forward_fn=fixture_forward)
        assert left['prefix_kept_positions']==right['prefix_kept_positions']
        if method=='random':assert left['random_case_seed']==right['random_case_seed']
    corrupted=copy.deepcopy(d1);corrupted['policy']['content_projection'][0,0]+=1
    torch.save(corrupted,tmp_path/'tampered.pt')
    with pytest.raises(ValueError,match='projection'):training.load_policy(tmp_path/'tampered.pt')


def test_validation_generates_answers_not_proxy_and_final_labels_stay_closed():
    from t2v3.task_adapter import validate_reward_pair
    backend=CPUFixture(Tokenizer());c,l=case(1,'validation');seen=[]
    old=backend.run
    def check(*args,**kwargs):
        assert kwargs['generate'] is True
        seen.append(kwargs)
        return old(*args,**kwargs)
    backend.run=check
    p=training.new_policy(matrix('cpu')[0],'cpu')
    assert training.evaluate(backend,p,matrix('cpu')[0],[(c,l)])==0
    assert len(seen)==2
    validate_reward_pair(c,l,allow_fixture=True)
    with pytest.raises(ValueError,match='Final'):
        validate_reward_pair({**c,'split':'final'},{**l,'split':'final'},allow_fixture=True)
    bad=copy.deepcopy(l);bad['askable_spans'][0]=[0,4]
    with pytest.raises(ValueError,match='ACTIVE'):validate_reward_pair(c,bad,allow_fixture=True)


def test_missing_main_index_and_fixture_cannot_be_a_real_pilot(tmp_path,fixture_bank):
    from t3.matrix_run import resolve_checkpoints
    from t2v2.training import write
    cfg=tmp_path/'configs';cfg.mkdir()
    for c in matrix('main'):write(cfg/(c['run_id']+'.json'),c)
    result=audit(cfg,tmp_path/'runs')
    assert result['complete_real_runs']==0 and not result['pass']
    write(tmp_path/'index.json',result)
    with pytest.raises(SystemExit,match='incomplete'):resolve_checkpoints(tmp_path/'index.json',tmp_path,{})
    config=matrix('pilot')[0]
    with pytest.raises(ValueError,match='Fixture'):
        training.train(config,Backend(CPUFixture(Tokenizer()).model,Tokenizer(),
           {'backend':'CPU_TENSOR_FIXTURE_NOT_LLM','precision':config['precision'],'mock_NOT_LLM':True}),tmp_path/'bad')


def test_validation_diagnosis_deduplicates_baselines_and_cannot_freeze_mock_results(tmp_path,fixture_bank):
    from t2v3.evaluation import diagnose
    from t2v3.freeze import create
    config=matrix('cpu')[0]
    backend=CPUFixture(Tokenizer())
    training.train(config,backend,tmp_path/'run')
    result=diagnose([tmp_path/'run/best.pt'],backend,tmp_path/'diagnosis')
    # Two schedules * (three shared baselines + RL + initial) * 2 cases + full once * 2.
    assert result['episodes']==22 and result['independent_validation_cases']==2
    rows=json.loads((tmp_path/'diagnosis/episodes.json').read_text())
    assert len([r for r in rows if r['method_id']=='full_cache'])==2
    assert all(r['split']=='validation' and not r['generation_skipped'] for r in rows)
    assert result['pilot_metrics'][0]['assessment']['decision']=='pending'
    assert result['pilot_metrics'][0]['scope']=='CPU_fixture'
    with pytest.raises(ValueError,match='Both fixed and shock'):
        create(tmp_path/'configs',tmp_path,tmp_path/'diagnosis/summary.json',tmp_path/'freeze.json')
    assert not (tmp_path/'freeze.json').exists()
    with pytest.raises(ValueError,match='Duplicate'):
        diagnose([tmp_path/'run/best.pt']*2,backend,tmp_path/'duplicate')


def test_v3_dependencies_and_strict_Task_P_scoring_are_in_T3_provenance():
    from t3.common import source_hashes
    from t3.scoring import score
    from t3.data import validate_pair
    from t1.runtime import validate_case
    hashes=source_hashes()
    assert 'scripts/t2v3/features.py' in hashes and 'scripts/t2/block_ops.py' in hashes
    assert score('synthetic_priority','Code: 0427',['0427'])['exact_match']==0
    assert score('synthetic_priority','0427',['0427'])['exact_match']==1
    c,l=case(9,'validation');validate_case(c);validate_pair(c,l)
    with pytest.raises(ValueError,match='leaked'):validate_pair({**c,'askable_spans':l['askable_spans']},l)


def test_freeze_requires_passing_real_pilots_and_exact_source_and_job(tmp_path):
    from t2v3.freeze import create,verify
    from t2v3.contract import VERSION,source_identity
    from t2v2.training import write,file_hash
    d={'schema_version':VERSION,'final_split_open':False,'source':source_identity(),
       'backend':{'precision':'bf16'},'independent_validation_cases':24,
       'pilot_metrics':[{'run_id':c['run_id'],'scope':'CPU_fixture'} for c in matrix('pilot')]}
    write(tmp_path/'diagnosis.json',d)
    with pytest.raises(ValueError,match='go/no-go'):create(tmp_path,tmp_path,tmp_path/'diagnosis.json',tmp_path/'freeze.json')
    assert not (tmp_path/'freeze.json').exists()
    # Fixture metadata to exercise freeze verification; not a real freeze or GPU pass.
    c=matrix('main')[0];write(tmp_path/'gate.json',{'CPU_TEST_ONLY':True})
    from t2v3.storage import TRAINER_VERSION
    frozen={'schema_version':VERSION,'trainer_version':TRAINER_VERSION,'status':'frozen_after_validation_pilots','final_split_open':False,
        'source':source_identity(),'gate_sha256':file_hash(tmp_path/'gate.json'),
        'jobs':[{'run_id':c['run_id'],'config_sha256':digest(c)}]}
    write(tmp_path/'fixture_freeze.json',frozen)
    verify(tmp_path/'fixture_freeze.json',c,tmp_path/'gate.json')
    with pytest.raises(ValueError,match='Job differs'):verify(tmp_path/'fixture_freeze.json',{**c,'learning_rate':.9},tmp_path/'gate.json')
    frozen['source']={};write(tmp_path/'fixture_freeze.json',frozen)
    with pytest.raises(ValueError,match='source'):verify(tmp_path/'fixture_freeze.json',c,tmp_path/'gate.json')
