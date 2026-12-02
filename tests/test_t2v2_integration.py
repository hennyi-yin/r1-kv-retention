"""Contract and failure/recovery tests; mock rollouts never count as Qwen evidence."""
import copy
import json
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from t2.policy import Retainer
from t2.protocol import digest
from t2v2.contract import budgets, matrix, plan, stream, validate
from t2v2.tasks import context_hash, score, validate_pair
from t2v2.runtime import run
from t2v2 import training


@pytest.mark.parametrize("length", [695, 1024, 1025])
def test_t3_paired_budget_and_common_chunks(length):
    early, late = plan(length,"early_drop"), plan(length,"late_drop")
    assert budgets(early)==budgets(late)
    assert [(r["start"],r["end"]) for r in early]==[(r["start"],r["end"]) for r in late]
    assert sum(r["end"]-r["start"] for r in early if r["capacity"]==256)==length//4
    if length==1024:
        assert budgets(early)["weighted_budget"]==458752
        assert [r["start"]//64 for r in early if r["capacity"]==256]==list(range(6,10))
        assert [r["start"]//64 for r in late if r["capacity"]==256]==list(range(10,14))
        assert budgets(plan(length,"fixed_448"))["weighted_budget"]==458752


@pytest.mark.parametrize("prediction,expected",[(" 0427\n",1),("427",0),("Code: 0427",0),
    ("0427 or 9031",0),("０４２７",0),("",0),("0427",1)])
def test_strict_ascii_reward(prediction,expected):
    assert score(prediction,["0427"])==expected


def test_natural_alias_normalization_and_empty_answer():
    assert score("Pacific Ocean.",["the Pacific Ocean","Pacific"],"squad_qa")==1
    assert score("the",["the"],"squad_qa")==0


def test_training_pool_replay_and_capacity_mix():
    configs=matrix()
    for c in configs:validate(c)
    assert len(configs)==9
    orders=[stream(c) for c in configs]
    assert all([i for i,_ in x]==[i for i,_ in orders[0]] for x in orders)
    assert len(set(i for i,_ in orders[0]))==256
    random_schedules=[s for _,s in stream(configs[3])]
    assert random_schedules.count("fixed_256")==2048
    assert random_schedules.count("fixed_512")==6144
    assert len(set(i for i,_ in orders[0][:256]))==256
    assert orders[0][:256]!=orders[0][256:512]


class TinyFrozen(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight=torch.nn.Parameter(torch.ones(1),requires_grad=False)
        self.generation_config=SimpleNamespace(eos_token_id=[9])


class TinyTokenizer:
    eos_token_id=9
    def decode(self,tokens,skip_special_tokens=True):
        return "".join("0427" if t==1 else "" for t in tokens)


def cache():
    return SimpleNamespace(layers=[SimpleNamespace(keys=torch.empty(1,1,0,2),values=torch.empty(1,1,0,2))])


def fake_forward(model,ids,state,old_positions,new_positions):
    values=torch.stack([new_positions.float()/1000,torch.ones(len(new_positions))],dim=-1)[None,None]
    state.layers[0].keys=torch.cat([state.layers[0].keys,values],dim=2)
    state.layers[0].values=torch.cat([state.layers[0].values,values],dim=2)
    logits=torch.zeros(1,len(ids),10)
    logits[0,-1,9 if int(ids[-1])==1 else 1]=10
    return SimpleNamespace(logits=logits),torch.cat([old_positions,new_positions])


def case(index=0,split="train"):
    prefix=[10+index]+[4]*1023
    c={"case_id":f"fixture-{split}-{index}","task_id":"synthetic_code","split":split,
       "prefix_ids":prefix,"query_ids":[7]*80,
       "decode":{"strategy":"greedy","max_new_tokens":12,"stop_token_ids":[9]}}
    l={"case_id":c["case_id"],"task_id":c["task_id"],"split":split,
       "gold_aliases":["0427"],"context_hash":context_hash(prefix),"evidence_token_span":[100,104]}
    return c,l


def test_policy_stops_at_prefix_query_writes_can_exceed_cap_and_labels_are_hidden():
    torch.manual_seed(1)
    policy=Retainer()
    c,l=case()
    result,_,_=run(TinyFrozen(),TinyTokenizer(),c,"fixed_256","rl",policy,
        detailed=True,forward_fn=fake_forward,cache_factory=cache)
    assert result["query_policy_calls"]==result["query_evictions"]==0
    assert all(e["phase"]=="prefix" for e in result["action_events"])
    assert result["resident_tokens_at_query"]<=256
    assert result["peak_resident_tokens"]>256
    assert result["generated_tokens"]==2 and result["generated_tokens_written_to_kv"]==1
    assert result["prediction_raw"]=="0427"
    assert not set(result["prefix_deleted_positions"]) & set(result["prefix_kept_positions"])
    assert not any(k in event for event in result["action_events"] for k in ["gold","query","target","case_id"])
    validate_pair(c,l)
    wrong={**l,"split":"final"}
    with pytest.raises(ValueError):validate_pair(c,wrong)
    with pytest.raises(ValueError,match="Final"):validate_pair({**c,"split":"final"},{**l,"split":"final"})


def test_max_norm_direction_and_diagnostic_min_direction_share_eligibility():
    c,_=case()
    outputs={m:run(TinyFrozen(),TinyTokenizer(),c,"fixed_256",m,
        forward_fn=fake_forward,cache_factory=cache)[0] for m in ["k_norm","k_norm_min_diag"]}
    for m,r in outputs.items():
        assert set(range(8)).issubset(r["prefix_kept_positions"])
        assert set(range(976,1024)).issubset(r["prefix_kept_positions"])
    assert outputs["k_norm"]["prefix_kept_positions"]!=outputs["k_norm_min_diag"]["prefix_kept_positions"]


def test_future_question_cannot_change_prefix_actions():
    c,_=case()
    torch.manual_seed(17)
    policy=Retainer()
    changed={**c,"query_ids":[8]*120}
    left=run(TinyFrozen(),TinyTokenizer(),c,"early_drop","rl",policy,detailed=True,
             forward_fn=fake_forward,cache_factory=cache)[0]
    right=run(TinyFrozen(),TinyTokenizer(),changed,"early_drop","rl",policy,detailed=True,
              forward_fn=fake_forward,cache_factory=cache)[0]
    assert left["prefix_kept_positions"]==right["prefix_kept_positions"]
    assert [e["features"] for e in left["action_events"]]==[e["features"] for e in right["action_events"]]
    assert left["input_hash"]!=right["input_hash"]


def test_actual_occupancy_reproduces_T3_worked_schedule_before_query():
    c,_=case()
    early=run(TinyFrozen(),TinyTokenizer(),c,"early_drop","sink_recent",forward_fn=fake_forward,cache_factory=cache)[0]
    late=run(TinyFrozen(),TinyTokenizer(),c,"late_drop","sink_recent",forward_fn=fake_forward,cache_factory=cache)[0]
    assert early["resident_tokens_at_query"]==512
    assert late["resident_tokens_at_query"]==384
    assert sum(r["resident_tokens_after_append"] for r in early["prefix_trace"])==5056
    assert sum(r["resident_tokens_after_append"] for r in late["prefix_trace"])==5056
    assert sum(r["chunk_tokens"]*r["resident_tokens_after_append"] for r in early["prefix_trace"])==323584


def test_pinned_local_tokenizer_replays_non_thinking_prompt_and_keeps_evidence():
    default_snapshot=Path(__file__).resolve().parents[1]/"models/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
    snapshot=Path(os.environ.get("R1_TOKENIZER_DIR",str(default_snapshot)))
    if not snapshot.exists():pytest.skip("Pinned tokenizer cache not available; never download in unit tests")
    from transformers import AutoTokenizer
    from t2v2.tasks import synthetic,render
    tokenizer=AutoTokenizer.from_pretrained(snapshot,local_files_only=True)
    for i in [0,1,2]:
        plain,label=synthetic(tokenizer,"validation",i)
        cue,cue_label=synthetic(tokenizer,"validation",i,cue=True)
        validate_pair(plain,label)
        assert len(plain["prefix_ids"])==1024
        assert plain["prefix_ids"]==cue["prefix_ids"]
        assert plain["query_ids"]!=cue["query_ids"]
        assert tokenizer.decode(cue["query_ids"]).endswith("Code:")
        start,end=label["evidence_token_span"]
        assert tokenizer.decode(plain["prefix_ids"][start:end])==label["gold_aliases"][0]
    a=render(tokenizer,"Shared records.\n","Ask for A")
    b=render(tokenizer,"Shared records.\n","Ask for B instead")
    assert a[0]==b[0]


def test_plain_and_code_cue_configs_cannot_be_merged_into_one_matrix(tmp_path):
    from t2v2.handoff import audit
    candidates=matrix("pilot")
    candidates[0]["prompt_version"]=matrix("pilot",code_cue=False)[0]["prompt_version"]
    configs=tmp_path/"configs";configs.mkdir()
    for c in candidates:
        validate(c)
        (configs/(c["run_id"]+".json")).write_text(json.dumps(c))
    with pytest.raises(ValueError,match="Unmatched"):
        audit(configs,tmp_path/"runs","pilot")


class FakeBackend:
    def __init__(self):
        self.model=TinyFrozen();self.tokenizer=TinyTokenizer()
        self.identity={"backend":"mock_NOT_LLM","precision":"fp16"}
    def run(self,*args,**kwargs):
        return run(self.model,self.tokenizer,*args,**kwargs,forward_fn=fake_forward,cache_factory=cache)


def test_atomic_resume_replays_without_duplicates_and_matches_uninterrupted_weights(tmp_path,monkeypatch):
    torch.set_num_threads(1)
    def bank(tok,config):
        train=[case(i) for i in range(config["train_pool_size"])]
        valid=[case(i+10,"validation") for i in range(config["validation_cases"])]
        return train,valid,digest({"train":train,"validation":valid})
    monkeypatch.setattr(training,"make_bank",bank)
    config={**matrix("pilot")[0],"train_pool_size":4,"validation_cases":1}
    initial=training.train(config,FakeBackend(),tmp_path/"resume",max_updates=1)
    assert not initial["complete"]
    # An interrupted temporary file is never mistaken for a committed update.
    (tmp_path/"resume/updates/u000002.pt.tmp").write_text("partial")
    recovered=training.train(config,FakeBackend(),tmp_path/"resume",resume=True)
    whole=training.train(config,FakeBackend(),tmp_path/"whole")
    assert recovered["pass"] and whole["pass"]
    p1,_=training.load_policy(tmp_path/"resume/final.pt")
    p2,_=training.load_policy(tmp_path/"whole/final.pt")
    assert all(torch.equal(v,p2.state_dict()[k]) for k,v in p1.state_dict().items())
    rows=[json.loads(s) for s in (tmp_path/"resume/episodes.jsonl").read_text().splitlines()]
    assert [r["episode_index"] for r in rows]==list(range(16))
    assert len({r["case_id"] for r in rows})==4
    changed={**config,"learning_rate":.001}
    with pytest.raises(ValueError,match="provenance"):
        training.train(changed,FakeBackend(),tmp_path/"resume",resume=True)
    from t2v2.handoff import audit
    configs=tmp_path/"configs";configs.mkdir()
    for c in matrix("pilot"):
        (configs/(c["run_id"]+".json")).write_text(json.dumps(c))
    legacy=tmp_path/"legacy.pt"
    torch.save({"schema_version":"t2-v1"},legacy)
    with pytest.raises(ValueError,match="Legacy"):training.load_policy(legacy)
    assert not audit(configs,tmp_path,"pilot")["pass"]


def test_external_T3_cases_are_scored_without_labels_reaching_runner(tmp_path,monkeypatch):
    import t2v2.backend as backend_module
    import t2v2_run
    backend=FakeBackend()
    monkeypatch.setattr(backend_module,"Backend",lambda gate:backend)
    config=matrix("pilot")[0]
    p=Retainer()
    checkpoint=tmp_path/"best.pt"
    torch.save({"schema_version":config["schema_version"],"config":config,"config_sha256":digest(config),
                "backend":backend.identity,"completed_updates":2,"policy":p.state_dict()},checkpoint)
    c,l=case(0,"validation")
    inputs=tmp_path/"inputs.jsonl";inputs.write_text(json.dumps(c)+"\n")
    labels=tmp_path/"labels.jsonl";labels.write_text(json.dumps(l)+"\n")
    result=t2v2_run.evaluate_cases(checkpoint,"unused",inputs,labels,tmp_path/"eval",["rl","full_cache"],["early_drop","late_drop"])
    assert result["episodes"]==3 and not result["final_split_open"]
    rows=[json.loads(s) for s in (tmp_path/"eval/episodes.jsonl").read_text().splitlines()]
    assert all(r["reward"]==1 for r in rows)
    assert rows[-1]["training_setting"] is None
    final_c,final_l={**c,"split":"final"},{**l,"split":"final"}
    inputs.write_text(json.dumps(final_c)+"\n");labels.write_text(json.dumps(final_l)+"\n")
    with pytest.raises(ValueError,match="Final"):
        t2v2_run.evaluate_cases(checkpoint,"unused",inputs,labels,tmp_path/"final",["rl"],["early_drop"])


def test_T3_export_preserves_scores_and_rejects_duplicate_joins(tmp_path):
    from t2_t3_export import export
    config=matrix("pilot")[0]
    checkpoint=tmp_path/"best.pt"
    torch.save({"schema_version":config["schema_version"],"config":config,"config_sha256":digest(config),
        "backend":{"backend":"fixture_NOT_LLM","precision":"fp16"},"completed_updates":2,
        "policy":Retainer().state_dict(),"source":{"fixture":"0"*64},"case_bank_sha256":"fixture-bank"},checkpoint)
    c,_=case(0,"validation")
    row=run(TinyFrozen(),TinyTokenizer(),c,"fixed_256","sink_recent",forward_fn=fake_forward,cache_factory=cache)[0]
    row["reward"]=0.0
    episodes=tmp_path/"episodes.jsonl";episodes.write_text(json.dumps(row)+"\n")
    result=export(episodes,checkpoint,tmp_path/"export.jsonl","fixture-run","a"*40)
    saved=json.loads((tmp_path/"export.jsonl").read_text())
    assert not result["rescored"] and saved["reward"]==row["reward"]
    assert saved["training_setting"] is None and saved["checkpoint_id"] is None
    assert saved["code_commit"]=="a"*40 and saved["case_manifest_id"]=="fixture-bank"
    episodes.write_text((json.dumps(row)+"\n")*2)
    with pytest.raises(ValueError,match="Duplicate"):
        export(episodes,checkpoint,tmp_path/"duplicate.jsonl","fixture-run","a"*40)
    assert not (tmp_path/"duplicate.jsonl").exists()
    natural={**row,"task_id":"squad_qa","scorer_version":"t3-squad-normalized-em-v1"}
    episodes.write_text(json.dumps(natural)+"\n")
    with pytest.raises(ValueError,match="prompt_version"):
        export(episodes,checkpoint,tmp_path/"missing_prompt.jsonl","fixture-run","a"*40)
    labels=tmp_path/"labels.jsonl"
    labels.write_text(json.dumps({"task_id":"squad_qa","split":row["split"],"case_id":row["case_id"],
        "context_hash":row["context_hash"],"prompt_version":"qa-fixture-v1"})+'\n')
    export(episodes,checkpoint,tmp_path/"natural.jsonl","fixture-run","a"*40,labels)
    saved=json.loads((tmp_path/"natural.jsonl").read_text())
    assert saved["scorer_version"]=="t3-squad-normalized-em-v1"
    assert saved["prompt_version"]=="qa-fixture-v1"
