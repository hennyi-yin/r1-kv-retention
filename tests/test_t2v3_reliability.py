"""Fault injection and estimator tests. CPU fixtures cannot certify real GPU jobs."""
import copy
import json
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from t2v3 import training, storage
from t2v3.audit import verify_run
from t2v3.contract import matrix
from t2v3.cpu_backend import CPUFixture
from t2v3.evaluation import diagnose, verify_diagnosis
from t2v3.objective import group_advantages, group_objective
from t2v3.rollout import validate_row
from t2v3.task_adapter import proxy_reward, validate_reward_pair
from test_t2v3_integration import Tokenizer, case
from t2.protocol import digest


@pytest.fixture(autouse=True)
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.fixture
def fixture_bank(monkeypatch):
    def bank(tok, config):
        train = [case(i) for i in range(config['train_pool_size'])]
        val = [case(i+20, 'validation') for i in range(config['validation_cases'])]
        return train, val, digest({'train': train, 'validation': val})
    monkeypatch.setattr(training, 'make_bank', bank)


def test_streamed_group_gradients_equal_full_batch_without_cross_case_baseline():
    torch.manual_seed(918)
    reference = torch.nn.Linear(3, 2)
    streamed = copy.deepcopy(reference)
    features = torch.randn(3, 3)
    actions = torch.tensor([[0,1,0,1], [1,1,0,0], [0,1,1,0]])
    rewards = [[0,.125,.25,.75], [.75,.5,.5,.25], [.25,.75,1,.5]]
    def objective(net, group):
        dist = torch.distributions.Categorical(logits=net(features[group]))
        return group_objective(rewards[group], list(dist.log_prob(actions[group])),
                               [dist.entropy()]*4, .003)[0]
    sum(objective(reference, g) for g in range(3)).div(3).backward()
    for g in range(3):
        (objective(streamed, g)/3).backward()
    for a,b in zip(reference.parameters(), streamed.parameters()):
        assert torch.allclose(a.grad,b.grad,atol=1e-7,rtol=1e-6)
    # Different problem difficulty offsets do not mix the baselines across cases.
    assert torch.allclose(group_advantages(rewards[0]), group_advantages([r+8 for r in rewards[0]]),atol=1e-6,rtol=0)


def test_rewards_detach_and_zero_variance_only_leaves_entropy_regularization():
    logits = torch.tensor([.4,-.3],requires_grad=True)
    rewards = torch.ones(4,requires_grad=True)
    dist = torch.distributions.Categorical(logits=logits)
    loss,adv,policy_loss,entropy_loss = group_objective(rewards,list(dist.log_prob(torch.tensor([0,1,0,1]))),[dist.entropy()]*4,.003)
    loss.backward()
    assert rewards.grad is None and adv.count_nonzero()==0
    assert float(policy_loss.detach())==0 and torch.equal(loss,entropy_loss)
    assert torch.isfinite(logits.grad).all()
    with pytest.raises(ValueError):group_advantages([1,float('nan')])


@pytest.mark.parametrize('full_batch',[False,True])
def test_only_one_optimizer_step_per_update_and_completed_resume_is_immutable(tmp_path,fixture_bank,monkeypatch,full_batch):
    steps=[];original=torch.optim.Adam.step
    def counted(self,*a,**k):steps.append(1);return original(self,*a,**k)
    monkeypatch.setattr(torch.optim.Adam,'step',counted)
    config=matrix('cpu')[0];root=tmp_path/'run'
    if full_batch:config={**config,'cases_per_update':8,'updates':1}
    result=training.train(config,CPUFixture(Tokenizer()),root)
    assert len(steps)==config['updates']==result['optimizer_steps']
    verified=verify_run(root,require_current=True)
    assert verified['best']['completed_updates']==(1 if full_batch else 2)  # initial is a separate control
    hashes={p.relative_to(root).as_posix():p.read_bytes() for p in root.rglob('*') if p.is_file()}
    assert training.train(config,CPUFixture(Tokenizer()),root,resume=True)==result
    assert {p.relative_to(root).as_posix():p.read_bytes() for p in root.rglob('*') if p.is_file()}==hashes
    assert len(steps)==config['updates']
    torch.manual_seed(872);state=torch.get_rng_state().clone()
    training.load_policy(root/'best.pt')
    assert torch.equal(state,torch.get_rng_state())


@pytest.mark.parametrize('update',[1,2])
def test_resume_rejects_corruption_in_any_committed_update(tmp_path,fixture_bank,update):
    root=tmp_path/'run';config=matrix('cpu')[0]
    training.train(config,CPUFixture(Tokenizer()),root,max_updates=2)
    path=root/'updates'/f'u{update:06d}.pt'
    path.write_bytes(path.read_bytes()+b'corrupt trailing bytes that torch.load may ignore')
    with pytest.raises(ValueError,match='hash mismatch'):
        training.train(config,CPUFixture(Tokenizer()),root,resume=True)
    assert not (root/'training.lock').exists()


def test_uncommitted_checkpoint_is_quarantined_and_replayed_exactly(tmp_path,fixture_bank,monkeypatch):
    root=tmp_path/'interrupted';config=matrix('cpu')[0]
    original=storage.write_atomic
    def fail_after_tensor_write(path,value):
        if Path(path).name=='journal.json' and len(value['updates'])==1:
            raise RuntimeError('Injected failure before commit point')
        return original(path,value)
    monkeypatch.setattr(storage,'write_atomic',fail_after_tensor_write)
    with pytest.raises(RuntimeError,match='Injected'):
        training.train(config,CPUFixture(Tokenizer()),root)
    assert json.loads((root/'journal.json').read_text())['updates']==[]
    assert (root/'updates/u000001.pt').exists() and not (root/'training.lock').exists()
    monkeypatch.setattr(storage,'write_atomic',original)
    training.train(config,CPUFixture(Tokenizer()),root,resume=True)
    training.train(config,CPUFixture(Tokenizer()),tmp_path/'whole')
    a,_=training.load_policy(root/'final.pt');b,_=training.load_policy(tmp_path/'whole/final.pt')
    assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
    assert len(list((root/'recovery_orphans').rglob('u000001.pt')))==1
    assert verify_run(root)['integrity']['train_episodes']==32


def test_validation_failure_after_step_resumes_from_last_committed_update(tmp_path,fixture_bank,monkeypatch):
    root=tmp_path/'run';config=matrix('cpu')[0]
    training.train(config,CPUFixture(Tokenizer()),root,max_updates=1)
    original=training.evaluate
    def fail(*a,**k):raise RuntimeError('Injected validation failure')
    monkeypatch.setattr(training,'evaluate',fail)
    with pytest.raises(RuntimeError,match='validation failure'):
        training.train(config,CPUFixture(Tokenizer()),root,resume=True)
    assert len(json.loads((root/'journal.json').read_text())['updates'])==1
    monkeypatch.setattr(training,'evaluate',original)
    training.train(config,CPUFixture(Tokenizer()),root,resume=True)
    training.train(config,CPUFixture(Tokenizer()),tmp_path/'whole')
    a,_=training.load_policy(root/'final.pt');b,_=training.load_policy(tmp_path/'whole/final.pt')
    assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())


def test_active_lock_and_corrupted_complete_outputs_cannot_be_overwritten(tmp_path,fixture_bank):
    root=tmp_path/'locked';root.mkdir();(root/'training.lock').write_text('existing process')
    with pytest.raises(RuntimeError,match='locked'):
        training.train(matrix('cpu')[0],CPUFixture(Tokenizer()),root,resume=True)
    assert (root/'training.lock').read_text()=='existing process'
    root=tmp_path/'done';training.train(matrix('cpu')[0],CPUFixture(Tokenizer()),root)
    manifest=(root/'manifest.json').read_bytes()
    (root/'groups.jsonl').write_text('corrupt')
    with pytest.raises(ValueError,match='Artifact hash'):
        training.train(matrix('cpu')[0],CPUFixture(Tokenizer()),root,resume=True)
    assert (root/'manifest.json').read_bytes()==manifest and (root/'groups.jsonl').read_text()=='corrupt'


@pytest.mark.parametrize('change',[lambda r:r.update(case_id='wrong case'),lambda r:r.update(query_evictions=1),
    lambda r:r.update(generated_tokens=1),lambda r:r['prefix_kept_positions'].append(0),
    lambda r:r.update(no_resurrection=False),lambda r:r['prefix_trace'][0].update(capacity=128)])
def test_bad_rollout_is_rejected_before_reward(change):
    backend=CPUFixture(Tokenizer());c,l=case()
    p=training.new_policy(matrix('cpu')[0],'cpu')
    row=backend.run(c,'fixed_448','rl',p,generate=False)[0]
    validate_row(row,c,'fixed_448',training=True)
    change(row)
    with pytest.raises(ValueError):validate_row(row,c,'fixed_448',training=True)


def test_invalid_training_row_never_commits_and_fixture_needs_explicit_scope(tmp_path,fixture_bank):
    c,l=case()
    with pytest.raises(ValueError,match='explicit CPU scope'):validate_reward_pair(c,l)
    validate_reward_pair(c,l,allow_fixture=True)
    backend=CPUFixture(Tokenizer());original=backend.run
    def bad(*a,**k):
        row,lp,en=original(*a,**k)
        if k.get('train'):row['query_policy_calls']=1
        return row,lp,en
    backend.run=bad
    with pytest.raises(ValueError,match='after prefix'):
        training.train(matrix('cpu')[0],backend,tmp_path/'bad')
    assert json.loads((tmp_path/'bad/journal.json').read_text())['updates']==[]
    for positions in [[1,1],[-1],[1024],[True]]:
        with pytest.raises(ValueError):proxy_reward(l,positions)


@pytest.mark.parametrize('kind',['summary','raw_score','duplicate'])
def test_diagnostic_scores_are_recomputed_from_hash_bound_predictions(tmp_path,fixture_bank,kind):
    from t2v2.training import file_hash
    root=tmp_path/'run';backend=CPUFixture(Tokenizer())
    training.train(matrix('cpu')[0],backend,root)
    out=tmp_path/'diag';diagnose([root/'best.pt'],backend,out)
    assert verify_diagnosis(out/'summary.json')['pilot_metrics'][0]['scope']=='CPU_fixture'
    summary=json.loads((out/'summary.json').read_text())
    if kind=='summary':summary['pilot_metrics'][0]['validation_gain_vs_initial']=1.
    else:
        rows=json.loads((out/'episodes.json').read_text())
        if kind=='raw_score':rows[0]['em']=1-rows[0]['em']
        else:rows.append(rows[0])
        (out/'episodes.json').write_text(json.dumps(rows))
        summary['episodes_sha256']=file_hash(out/'episodes.json')
    (out/'summary.json').write_text(json.dumps(summary))
    with pytest.raises(ValueError):verify_diagnosis(out/'summary.json')


def test_semantic_audit_rejects_rehashed_but_uncommitted_validation_score(tmp_path,fixture_bank):
    from t2v2.training import file_hash
    root=tmp_path/'run';training.train(matrix('cpu')[0],CPUFixture(Tokenizer()),root)
    path=root/'validation.jsonl';rows=[json.loads(s) for s in path.read_text().splitlines()]
    rows[0]['score']=.5;path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    manifest=json.loads((root/'manifest.json').read_text());manifest['artifact_sha256']['validation.jsonl']=file_hash(path)
    (root/'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='Validation scores differ'):verify_run(root)


def test_resume_rejects_changed_numerical_execution_settings(tmp_path,fixture_bank):
    root=tmp_path/'run';config=matrix('cpu')[0]
    training.train(config,CPUFixture(Tokenizer()),root,max_updates=1)
    before=torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(not before)
        with pytest.raises(ValueError,match='provenance'):
            training.train(config,CPUFixture(Tokenizer()),root,resume=True)
    finally:torch.use_deterministic_algorithms(before)


def test_training_rejects_frozen_model_left_in_train_mode(tmp_path,fixture_bank):
    backend=CPUFixture(Tokenizer());backend.model.train()
    with pytest.raises(ValueError,match='evaluation mode'):
        training.train(matrix('cpu')[0],backend,tmp_path/'bad')
    assert not (tmp_path/'bad').exists()


def test_declared_precision_cannot_relabel_actual_frozen_model_dtype(tmp_path,fixture_bank):
    backend=CPUFixture(Tokenizer());backend.model.double()
    with pytest.raises(ValueError,match='Actual frozen-model dtype'):
        training.train(matrix('cpu')[0],backend,tmp_path/'bad')
    assert not (tmp_path/'bad').exists()
