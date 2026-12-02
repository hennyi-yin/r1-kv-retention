"""Native T1 contracts; all checkpoints in this file are CPU fixtures."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from t1.policies import load_checkpoint
from t1.queue import execute
from t1.queue import file_hash
from t1.schedules import standard_plans,check_pair,make_plan
from t2.policy import Retainer
from t2.protocol import digest
from t2v2.contract import matrix
from t3.matrix_run import resolve_checkpoints
from t3.runtime import Episode,case_random_seed
from t3.policy import BlockScorer
from t3.runtime import RL_FEATURES
from t1_native import make_cells


def native(path, history=True):
    config=matrix("pilot")[0];config["history_features"]=history
    torch.save({"schema_version":"t2-t3-prefix-v2","config":config,"config_sha256":digest(config),
                "completed_updates":2,"backend":{"precision":"fp16","backend":"TEST_ONLY"},
                "policy":Retainer().state_dict()},path)


def test_native_checkpoint_boundary_precision_and_history(tmp_path):
    path=tmp_path/"best.pt";native(path,False)
    policy,info=load_checkpoint(path,"fp16","cpu")
    assert info["stage"]=="pilot" and info["schema"]=="t2-t3-prefix-v2"
    assert not policy.history_features and policy.expected_precision=="fp16"
    with pytest.raises(ValueError,match="precision"):load_checkpoint(path,"bf16","cpu")
    torch.save({"schema":"r1-t2-policy-v1","features":RL_FEATURES,
                "policy":BlockScorer(torch.ones(9)).state_dict()},path)
    with pytest.raises(ValueError,match="Withdrawn"):load_checkpoint(path,"fp16","cpu")


def test_pilot_index_cannot_fill_main_matrix(tmp_path):
    path=tmp_path/"index.json";path.write_text(json.dumps({"schema_version":"t2-t3-prefix-v2","stage":"pilot","checkpoints":[]}))
    with pytest.raises(SystemExit,match="Pilot"):resolve_checkpoints(path,tmp_path,{})
    path.write_text(json.dumps({"schema_version":"t2-t3-prefix-v2","stage":"main","pass":False,"checkpoints":[]}))
    with pytest.raises(SystemExit,match="incomplete"):resolve_checkpoints(path,tmp_path,{})


def test_main_index_validates_checkpoint_payload_and_unique_seeds(tmp_path):
    rows=[]
    for config in matrix("main"):
        path=tmp_path/config["run_id"]/"best.pt";path.parent.mkdir()
        backend={"backend":"TEST_ONLY","precision":"fp16"}
        payload={"schema_version":"t2-t3-prefix-v2","config":config,"config_sha256":digest(config),
                 "completed_updates":32,"backend":backend,"policy":Retainer().state_dict()}
        torch.save(payload,path)
        rows.append({"checkpoint_id":config["run_id"]+"-best","checkpoint_path":path.relative_to(tmp_path).as_posix(),
                     "status":"complete","training_setting":config["regime"],"policy_seed":config["policy_seed"],
                     "config_sha256":digest(config),"selection_update":32,"backend":backend,"checkpoint_sha256":file_hash(path)})
    index={"schema_version":"t2-t3-prefix-v2","stage":"main","pass":True,"checkpoints":rows}
    path=tmp_path/"index.json";path.write_text(json.dumps(index))
    assert len(resolve_checkpoints(path,tmp_path,{})[0])==9
    # A false main label on a pilot checkpoint must fail even if its hash matches.
    first=tmp_path/rows[0]["checkpoint_path"];native(first)
    rows[0]["checkpoint_sha256"]=file_hash(first);path.write_text(json.dumps(index))
    with pytest.raises(SystemExit,match="payload"):resolve_checkpoints(path,tmp_path,{})


def test_native_episode_precision_rejects_transfer(tmp_path):
    path=tmp_path/"best.pt";native(path)
    policy,_=load_checkpoint(path,"fp16","cpu")
    model=torch.nn.Linear(1,1)
    with pytest.raises(ValueError,match="precision"):
        Episode(model,{"case_id":"TEST_ONLY","prefix_ids":[1]*1024},"early_drop","rl",policy)


def test_schedule_pair_and_external_events():
    for n in [695,1024,1025,2048]:
        plans=standard_plans(n);assert check_pair(plans["early_drop"],plans["late_drop"])["pass"]
    plan=make_plan(1024,{"id":"custom","initial_capacity":512,
        "events":[{"at_token":200,"capacity":128},{"at_token":400,"capacity":512}]})
    assert next(r for r in plan if r["start"]==200)["capacity"]==128


def test_profile_matrix_keeps_tasks_and_references_separate():
    cases=[{"case_id":str(i),"task_id":task,"prompt_version":pv} for task,pv in
        [("synthetic_code","syn"),("squad_qa","qa"),("squad_qa","qa-closedbook-v1")] for i in range(3)]
    spec={"pilot_run_ids":[c["run_id"] for c in matrix("pilot")],"schedules":["fixed_256","fixed_448","fixed_512","early_drop","late_drop"],"repeats":2,"order_seed":31415}
    cells=make_cells(cases,spec)
    assert len(cells)==441 and sum(c["phase"]=="measurement" for c in cells)==378
    assert len({digest(c) for c in cells})==441
    assert len(make_cells(cases,spec,tiny=True))==16


def test_atomic_queue_retries_only_failed_and_rejects_tamper(tmp_path):
    seen=[]
    def initial(c):
        seen.append(c["i"])
        if c["i"]==2:raise RuntimeError("TEST_ONLY failure")
        return {"TEST_ONLY":True,"i":c["i"]}
    cells=[{"i":1},{"i":2}]
    _,completion=execute(tmp_path,cells,{"version":2},initial)
    assert not completion["pass"]
    def retry(c):seen.append(c["i"]);return {"TEST_ONLY":True,"i":c["i"]}
    ledger,completion=execute(tmp_path,cells,{"version":2},retry,True)
    assert completion["pass"] and seen==[1,2,2]
    with pytest.raises(ValueError):execute(tmp_path,cells,{"version":3},retry,True)
    row=next(iter(ledger["cells"].values()));(tmp_path/row["result_file"]).write_text("tampered")
    with pytest.raises(RuntimeError):execute(tmp_path,cells,{"version":2},retry,True)


def test_queue_exclusive_lock(tmp_path):
    (tmp_path/"queue.lock").write_text("TEST_ONLY")
    with pytest.raises(RuntimeError,match="locked"):execute(tmp_path,[{"i":1}],{},lambda c:c)
