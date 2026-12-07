"""CPU-only scientific/engineering checks; no fixture is a Qwen result."""
import copy
import itertools
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from t2.block_ops import block_layout,legacy_features
from t2.eviction import evict
from t2.policy import Retainer
from t2.protocol import digest
from t2v3.features import fixed_projection,raw_features,normalize_candidates,PER_CANDIDATE
from t2v3.policy import RetainerV3
from t2v3.training import group_advantages,train,load_policy
from t2v3.contract import matrix,group_stream,validate
from t2v3.task_adapter import proxy_reward
from t2v3.acceptance import assess_pilot


@pytest.fixture(autouse=True)
def single_thread():
    old=torch.get_num_threads();torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def cache_for(pos,grad=False):
    g=torch.Generator().manual_seed(337)
    return SimpleNamespace(layers=[SimpleNamespace(
        keys=torch.randn(1,2,len(pos),128,generator=g,requires_grad=grad),
        values=torch.randn(1,2,len(pos),128,generator=g,requires_grad=grad)) for _ in range(15)])


def reference_features(cache,pos,cap,delta,projection=None):
    ids=(pos//16).unique(sorted=True);rows=[]
    keys=cache.layers[-1].keys.float().square().mean((0,1,3)).sqrt()
    vals=cache.layers[-1].values.float().square().mean((0,1,3)).sqrt()
    for block in ids:
        mask=pos//16==block
        row=torch.stack([pos[mask].float().mean()/max(int(pos.max()),1),keys[mask].mean()/10,
            vals[mask].mean()/10,torch.tensor(len(pos)/1024),torch.tensor(cap/1024),torch.tensor(delta/1024),
            mask.float().sum()/16,block.float()/128,torch.tensor(1.)])
        if projection is not None:
            token=cache.layers[14].values.float().mean(1)[0][mask]
            row=torch.cat([row,torch.cat([token.mean(0),token.max(0).values])@projection])
        rows.append(row)
    return torch.stack(rows)


@pytest.mark.parametrize("partial",[False,True])
def test_vectorized_features_match_independent_mask_reference_with_holes(partial):
    pos=torch.cat([torch.arange(0,49),torch.arange(72,169),torch.arange(210,259)])
    if partial:pos=pos[:-5]
    cache=cache_for(pos);projection=fixed_projection()
    assert torch.allclose(legacy_features(cache,pos,128,-128),reference_features(cache,pos,128,-128),atol=2e-6)
    assert torch.allclose(raw_features(cache,pos,128,-128,projection),reference_features(cache,pos,128,-128,projection),atol=2e-6)


def test_candidate_only_normalization_singleton_constant_state_and_masks():
    x=torch.randn(10,25);x[:,3:6]=torch.tensor([.5,.25,-.25]);x[:,8]=1
    y=normalize_candidates(x)
    assert torch.allclose(y[:,PER_CANDIDATE].mean(0),torch.zeros(len(PER_CANDIDATE)),atol=2e-6)
    assert torch.equal(y[:,[3,4,5,8]],x[:,[3,4,5,8]])
    one=normalize_candidates(x[:1]);assert torch.isfinite(one).all()
    assert torch.equal(one[:,PER_CANDIDATE],torch.zeros(1,len(PER_CANDIDATE)))
    masked=normalize_candidates(x,False,False)
    assert masked[:,9:].count_nonzero()==0 and masked[:,5].count_nonzero()==0


def test_projection_buffer_temperature_and_gradient_isolation():
    pos=torch.arange(256);cache=cache_for(pos,True);policy=RetainerV3()
    assert sum(p.numel() for p in policy.parameters())==1730
    assert policy.content_projection.shape==(256,16) and not policy.content_projection.requires_grad
    x=policy.raw_block_features(cache,pos,128,-128)
    assert not x.requires_grad
    logits=policy(policy.normalize_candidates(x[block_layout(pos).eligible]))
    logits[0].backward()
    assert policy.log_tau.grad is not None and all(layer.values.grad is None and layer.keys.grad is None for layer in cache.layers)
    assert torch.equal(policy.content_projection,RetainerV3().content_projection)
    with torch.no_grad():policy.log_tau.fill_(-100)
    policy.constrain_temperature();assert float(policy.temperature)>0 and float(policy.log_tau)==-4


def test_ablation_has_same_parameters_and_cannot_observe_content_even_direct_forward():
    full=RetainerV3();abl=RetainerV3(content_features=False)
    abl.load_state_dict(full.state_dict())
    x=torch.randn(8,25);changed=x.clone();changed[:,9:]+=100
    assert torch.equal(abl(x),abl(changed))
    assert not torch.equal(full(x),full(changed))
    assert sum(p.numel() for p in full.parameters())==sum(p.numel() for p in abl.parameters())


@pytest.mark.parametrize("method",["recent","random","position_only"])
def test_cheap_baselines_skip_rms_and_content_and_gather_once(method,monkeypatch):
    import t2.eviction as module
    def forbidden(*args,**kwargs):raise AssertionError("Unnecessary feature computation")
    monkeypatch.setattr(module,"legacy_features",forbidden);monkeypatch.setattr(module,"block_rms",forbidden)
    original=module.compact;calls=[]
    def gather(cache,indices):calls.append(indices.clone());return original(cache,indices)
    monkeypatch.setattr(module,"compact",gather)
    pos=torch.arange(512);cache=cache_for(pos);old_storage=cache.layers[0].keys.untyped_storage().nbytes()
    kept,_,_,dropped=module.evict(cache,pos,128,method,None,False,random.Random(8),-384)
    assert len(calls)==1 and len(kept)<=128
    assert set(range(8)).issubset(kept.tolist()) and set(range(464,512)).issubset(kept.tolist())
    assert not set(kept.tolist())&set(dropped)
    assert cache.layers[0].keys.untyped_storage().nbytes()<old_storage
    restored,*_=module.evict(cache,kept,1024,method,None,False,random.Random(8),896)
    assert torch.equal(restored,kept)


def test_v2_greedy_actions_match_old_recompute_reference():
    pos=torch.arange(512);cache=cache_for(pos);policy=Retainer()
    expected=pos.clone();reference=copy.deepcopy(cache)
    while len(expected)>128:
        layout=block_layout(expected);eligible=layout.eligible
        features=reference_features(reference,expected,128,-384)[eligible]
        chosen=layout.ids[eligible[int(policy(features).argmax())]]
        keep=(expected//16!=chosen).nonzero().flatten()
        for layer in reference.layers:
            layer.keys=layer.keys.index_select(2,keep);layer.values=layer.values.index_select(2,keep)
        expected=expected[keep]
    actual,*_=evict(cache,pos,128,"policy",policy,False,random.Random(0),-384)
    assert torch.equal(actual,expected)


def test_group_baseline_exact_expected_gradient_is_unbiased():
    logits=torch.tensor([.2,-.3],requires_grad=True);p=logits.softmax(0)
    terms=[]
    for actions in itertools.product([0,1],repeat=4):
        indices=torch.tensor(actions);rewards=(indices==0).float()
        advantage=group_advantages(rewards)
        probability=p[indices].prod().detach()
        terms.append(-probability*(advantage*p[indices].log()).mean())
    actual=torch.autograd.grad(torch.stack(terms).sum(),logits,retain_graph=True)[0]
    expected=torch.autograd.grad(-p[0],logits)[0]
    assert torch.allclose(actual,expected,atol=1e-6)
    assert torch.equal(group_advantages([.5]*4),torch.zeros(4))
    with pytest.raises(ValueError):group_advantages([1])


def test_observable_content_positive_control_learns_with_group_baseline():
    torch.manual_seed(41);policy=RetainerV3();opt=torch.optim.Adam(policy.parameters(),lr=.003)
    x=torch.zeros(2,25);x[0,9]=1;x[1,9]=-1
    initial=float(policy(x).softmax(0)[0].detach());g=torch.Generator().manual_seed(227)
    for _ in range(100):
        dist=torch.distributions.Categorical(logits=policy(x))
        actions=torch.multinomial(dist.probs,4,replacement=True,generator=g)
        advantage=group_advantages((actions==0).float())
        loss=-(advantage*dist.log_prob(actions)).mean()-.003*dist.entropy()
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(policy.parameters(),1);opt.step();policy.constrain_temperature()
    assert float(policy(x).softmax(0)[0])>max(.95,initial+.2)


def test_proxy_counts_all_spans_and_ignores_future_target():
    label={"askable_spans":[[16,20],[32,36]],"evidence_token_span":[16,20],"gold_aliases":["0427"]}
    assert proxy_reward(label,list(range(64)))==1
    assert proxy_reward(label,[p for p in range(64) if p!=35])==.5
    assert proxy_reward({**label,"evidence_token_span":[32,36],"gold_aliases":["9999"]},range(64))==1
    with pytest.raises(ValueError):proxy_reward({"askable_spans":[]},range(64))


def test_matrices_grouped_schedules_and_ablations():
    main=matrix("main");abl=matrix("ablation");control=matrix("control")
    assert len(main)==9 and len(abl)==len(control)==3
    for c in main+abl+control:validate(c)
    assert all(c["updates"]*c["cases_per_update"]*c["group_size"]==1536 for c in main+abl+control)
    assert all(not c["content_features"] for c in abl)
    streams=[group_stream(c) for c in main]
    assert all([i for i,_ in s]==[i for i,_ in streams[0]] for s in streams)
    random_schedule=group_stream(next(c for c in main if c["regime"]=="episode_random"))
    assert sum(s=="fixed_256" for _,s in random_schedule)==96
    assert all(c["validation_schedules"]==["fixed_448","id_shock"] for c in main)


def test_cpu_evidence_cannot_approve_gpu_pilot():
    assert assess_pilot({})["decision"]=="pending"
    metrics={"scope":"CPU_fixture","gpu_gate_pass":True,"full_cache_em":1.,"groups_with_reward_variation":1.,
        "finite_gradients":True,"frozen_llm":True,"query_policy_calls":0,"training_generated_tokens":0,
        "validation_gain_vs_initial":1.,"validation_gain_vs_baseline":1.,"proxy_validation_correlation_checked":True,
        "proxy_em_correlation":.5,"query_evictions":0,"case_coverage_verified":True,
        "paired_validation_cases":24,"validation_schedules":["fixed_448","id_shock"]}
    assert assess_pilot(metrics)["decision"]=="pending"
    metrics["scope"]="real_gpu_validation"
    assert assess_pilot(metrics)["decision"]=="proceed_to_frozen_main"
    metrics["training_generated_tokens"]=1
    assert assess_pilot(metrics)["decision"]=="negative_result_or_debug_before_cutoff"


def test_v3_sequential_sampling_log_probability_matches_per_delete_reference():
    torch.manual_seed(82);policy=RetainerV3()
    pos=torch.arange(512);cache=cache_for(pos);reference=copy.deepcopy(cache)
    expected=pos.clone();g1=torch.Generator().manual_seed(812);g2=torch.Generator().manual_seed(812)
    logs=[];entropies=[]
    while len(expected)>128:
        layout=block_layout(expected);eligible=layout.eligible
        x=policy.normalize_candidates(reference_features(reference,expected,128,-384,policy.content_projection)[eligible])
        dist=torch.distributions.Categorical(logits=policy(x))
        action=torch.multinomial(dist.probs,1,generator=g1).squeeze(0)
        logs.append(dist.log_prob(action));entropies.append(dist.entropy())
        block=layout.ids[eligible[action]]
        keep=(expected//16!=block).nonzero().flatten()
        for layer in reference.layers:
            layer.keys=layer.keys.index_select(2,keep);layer.values=layer.values.index_select(2,keep)
        expected=expected[keep]
    actual,lp,en,_=evict(cache,pos,128,'policy',policy,True,random.Random(0),-384,action_generator=g2)
    assert torch.equal(expected,actual)
    assert torch.allclose(torch.stack(logs),torch.stack(lp),atol=2e-6)
    assert torch.allclose(torch.stack(entropies),torch.stack(en),atol=2e-6)


def test_published_candidate_configs_match_current_declared_matrix():
    from t2v3.contract import source_identity
    root=Path(__file__).resolve().parents[1]/'configs/t2/v3_bf16'
    manifest=json.loads((root/'manifest.json').read_text())
    assert manifest['status']=='candidate_not_frozen' and not manifest['final_split_open']
    assert manifest['source']==source_identity()
    configs=[c for stage in ['pilot','main','ablation','control','cpu'] for c in matrix(stage)]
    assert len(configs)==len(manifest['jobs'])==18
    for config in configs:
        actual=json.loads((root/(config['run_id']+'.json')).read_text())
        assert actual==config
        assert {'run_id':config['run_id'],'sha256':digest(config)} in manifest['jobs']
