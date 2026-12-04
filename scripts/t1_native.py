"""Fresh native T2/T3 correctness, pilot integration, profiling and reproduction."""
import argparse
import copy
import gc
import gzip
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import time

import torch
import transformers
from r1_common import ROOT, MODEL_ID, MODEL_REVISION
from t1.queue import execute, file_hash, write_atomic
from t1.runtime import VERSION, load_model, run, forward, validate_case
from t1.policies import load_checkpoint
from t1.gates import engineering
from t1.schedules import digest, standard_plans, check_pair
from t2v2.contract import matrix, source_identity
from t2v2.training import train
from t2v2.tasks import synthetic
from t2v2.runtime import run as t2_run
from t3.common import read_jsonl, write_jsonl, context_hash
from t3.data import validate_pair
from t3.runtime import run_episode, case_random_seed
from t3.scoring import score

CONFIG = ROOT/"configs/t1_native_v2"
SCHEDULES = ["fixed_256", "fixed_448", "fixed_512", "early_drop", "late_drop"]


def sources():
    files = [p for folder in ["t1", "t2", "t2v2", "t2v3", "t3"] for p in sorted((ROOT/"scripts"/folder).glob("*.py"))]
    files += [ROOT/"scripts"/n for n in ["t1_native.py", "r1_common.py", "r1_feasibility.py", "t3_run.py", "t2v3_run.py", "t3_taskp.py"]]
    return {p.relative_to(ROOT).as_posix(): file_hash(p) for p in files}


def assets(model_dir):
    expected = json.loads((CONFIG/"model_assets.json").read_text())
    if not model_dir: return {"hub_revision": MODEL_REVISION}
    path = Path(model_dir)
    verified = {name: file_hash(path/name) for name in expected["weight_lfs_sha256"]}
    if verified != expected["weight_lfs_sha256"]: raise ValueError("Pinned weight SHA256 mismatch")
    return {"verified_weights": verified, "json_files": {p.name: file_hash(p) for p in sorted(path.glob("*.json"))}}


def prepare():
    destination = CONFIG/"inputs"
    if destination.exists(): raise ValueError("Prepared inputs already exist")
    cases, labels = [], []
    base = ROOT/"artifacts/t3_m2/data/validation"
    for pv in ["syn-v1-qwen3-nonthinking-codecue", "qa-v1-qwen3-nonthinking-answercue"]:
        inputs = read_jsonl(base/pv/"inputs.jsonl.gz")
        by_id = {l["case_id"]: l for l in read_jsonl(base/pv/"labels.jsonl.gz")}
        chosen, articles = [], set()
        for c in inputs:
            label = by_id[c["case_id"]]
            if c["task_id"] == "squad_qa" and label["article_id"] in articles: continue
            if c["task_id"] == "squad_qa": articles.add(label["article_id"])
            validate_pair(c, label); chosen.append((c,label))
            if len(chosen) == 3: break
        cases += [c for c,l in chosen]; labels += [l for c,l in chosen]
    pv = "qa-closedbook-v1-qwen3-nonthinking-answercue"
    qa_ids = {c["case_id"] for c in cases if c["task_id"] == "squad_qa"}
    cb = [c for c in read_jsonl(base/pv/"inputs.jsonl.gz") if c["case_id"] in qa_ids]
    cb_labels = {l["case_id"]: l for l in read_jsonl(base/pv/"labels.jsonl.gz")}
    cases += cb; labels += [cb_labels[c["case_id"]] for c in cb]
    if len(cases) != 9: raise ValueError("Expected three synthetic, three QA and three closed-book cases")
    write_jsonl(destination/"cases.jsonl.gz", cases); write_jsonl(destination/"labels.jsonl.gz", labels)
    spec = {"schema":"t1-native-study-v2", "dataset_id":"t3-published-validation-t1-native-three-per-task",
        "precision":"fp16", "repeats":2, "schedules":SCHEDULES, "order_seed":31415,
        "pilot_run_ids":[c["run_id"] for c in matrix("pilot", "fp16")],
        "training_scope":"three native integration pilots, not the nine main experiments",
        "query_feeding":"whole question in one forward, T3 default", "final_split_open":False,
        "cases_sha256":file_hash(destination/"cases.jsonl.gz"), "labels_sha256":file_hash(destination/"labels.jsonl.gz")}
    write_atomic(CONFIG/"study.json", spec)
    write_atomic(CONFIG/"schedule_pair_checks.json", {str(n):check_pair(standard_plans(n)["early_drop"],standard_plans(n)["late_drop"]) for n in [695,1024,1025,2048]})
    print(json.dumps({"prepared":len(cases),"final_split_open":False}))


def make_cells(cases, spec, tiny=False):
    pilots = spec["pilot_run_ids"]
    if tiny:
        cases = [next(c for c in cases if c["task_id"] == "synthetic_code"),
                 next(c for c in cases if c["task_id"] == "squad_qa" and not c["prompt_version"].startswith("qa-closedbook"))]
    measured, warm = [], {}
    for c in cases:
        cb = c["prompt_version"].startswith("qa-closedbook")
        for pid in (["closed_book"] if cb else ((pilots[:1]+["sink_recent"]) if tiny else pilots+["sink_recent","k_norm","random","full_cache"])):
            method = "rl" if pid in pilots else pid
            schedules = [None] if method in ["full_cache","closed_book"] else (["early_drop","late_drop"] if tiny else spec["schedules"])
            for schedule in schedules:
                for repeat in range(1 if tiny else spec["repeats"]):
                    cell = {"case_id":c["case_id"],"prompt_version":c["prompt_version"],"policy_id":pid,
                            "method_id":method,"schedule_id":schedule,"repeat":repeat,"phase":"measurement"}
                    measured.append(cell)
                    key = (c["prompt_version"],pid,schedule)
                    if key not in warm: warm[key] = {**cell,"phase":"warmup","repeat":0}
    random.Random(spec["order_seed"]).shuffle(measured)
    return list(warm.values())+measured


def validate_data(cases, labels):
    key = lambda r:(r["case_id"],r["prompt_version"])
    by_case, by_label = {key(c):c for c in cases}, {key(l):l for l in labels}
    if len(by_case) != len(cases) or len(by_label) != len(labels) or by_case.keys() != by_label.keys(): raise ValueError("Case/label join mismatch")
    for k,c in by_case.items():
        validate_case(c)
        label = by_label[k]
        if c["split"] != "validation" or label["split"] != "validation": raise ValueError("Only validation inputs accepted")
        if label["context_hash"] != context_hash(c["prefix_ids"]): raise ValueError("Context mismatch")
        if not c["prompt_version"].startswith("qa-closedbook"): validate_pair(c,label)
    return by_case, by_label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode",choices=["prepare","gate","pilots","profile","reproduce","interop"])
    ap.add_argument("--model-dir",default=os.environ.get("R1_MODEL_DIR"))
    ap.add_argument("--output")
    ap.add_argument("--gate",default="results/t1_native_gate_v3/gate.json")
    ap.add_argument("--pilots",default="results/t1_native_pilots")
    ap.add_argument("--resume",action="store_true")
    args = ap.parse_args()
    if args.mode == "prepare": prepare(); return
    if not args.output: ap.error("--output is required")
    spec = json.loads((CONFIG/"study.json").read_text())
    inp = CONFIG/"inputs"
    if file_hash(inp/"cases.jsonl.gz") != spec["cases_sha256"] or file_hash(inp/"labels.jsonl.gz") != spec["labels_sha256"]:
        raise ValueError("Prepared input changed")
    cases, labels = read_jsonl(inp/"cases.jsonl.gz"),read_jsonl(inp/"labels.jsonl.gz")
    by_case, by_label = validate_data(cases,labels)
    snapshot = sources()
    verified_assets = assets(args.model_dir)
    model,tok = load_model(args.model_dir,spec["precision"])
    provenance = {"runtime":VERSION,"source_hashes":snapshot,"model_assets":verified_assets,
        "spec_sha256":digest(spec),"model_revision":MODEL_REVISION,"precision":spec["precision"],
        "gpu":torch.cuda.get_device_name(),"torch":str(torch.__version__),"transformers":transformers.__version__,
        "cuda":torch.version.cuda,"dataset_id":spec["dataset_id"],"final_split_open":False}
    output = ROOT/args.output
    if args.mode == "gate":
        if output.exists(): raise ValueError("Fresh gate output required")
        from t2.policy import Retainer
        torch.manual_seed(7917)
        policy=Retainer().cuda().eval(); policy.action_diagnostics=None
        result, records = engineering(model,tok,cases[0],policy)
        custom = run(model,tok,cases[0],"custom_repeated_drop","sink_recent",capacity_plan=standard_plans(1024)["repeated_drop"])
        result["external_repeated_drop_pass"] = custom["no_resurrection"] and all(t["resident_tokens_after_append"]<=t["capacity"] for t in custom["prefix_trace"])
        if not result["external_repeated_drop_pass"]: raise RuntimeError("Custom schedule failed")
        write_atomic(output/"gate.json",{**result,"provenance":provenance})
        write_atomic(output/"episodes.json",records+[custom]);print(json.dumps({"gate_pass":result["pass"]}));return
    gate = json.loads((ROOT/args.gate).read_text())
    for name in ["source_hashes","model_assets","precision","gpu","torch","transformers","cuda"]:
        if provenance[name] != gate["provenance"][name]: raise ValueError("Stale engineering gate: "+name)
    if not gate["pass"]: raise ValueError("Engineering gate did not pass")
    if args.mode == "pilots":
        if output.exists(): raise ValueError("Fresh native pilot root required")
        class Backend:
            def __init__(self):
                self.model,self.tokenizer=model,tok
                self.identity={"backend":"qwen_cuda","precision":spec["precision"],"model_revision":MODEL_REVISION,
                    "gpu":provenance["gpu"],"torch":provenance["torch"],"transformers":provenance["transformers"],
                    "environment_contract":"prefix-freeze-no-query-eviction-v2","verified_model_assets":verified_assets,
                    "t1_forward_sha256":file_hash(ROOT/"scripts/t1/runtime.py")}
            def run(self,*a,**kw): return t2_run(self.model,self.tokenizer,*a,forward_fn=forward,**kw)
        backend = Backend(); registry=[]
        for config in matrix("pilot",spec["precision"]):
            result=train(config,backend,output/config["run_id"])
            path=output/config["run_id"]/"best.pt"
            registry.append({"run_id":config["run_id"],"checkpoint_id":config["run_id"]+"-best",
                "checkpoint_path":path.relative_to(output).as_posix(),"checkpoint_sha256":file_hash(path),
                "training_setting":config["regime"],"policy_seed":config["policy_seed"],"role":"integration_pilot",
                "status":"complete" if result["pass"] else "failed","backend":backend.identity})
        write_atomic(output/"checkpoint_index.json",{"schema_version":"t2-t3-prefix-v2","stage":"pilot",
            "scope":"T1 integration only; not main training completion", "checkpoints":registry,"pass":all(r["status"]=="complete" for r in registry)})
        write_atomic(output/"provenance.json",provenance);print(json.dumps({"native_pilots":len(registry),"main_runs":0}));return
    pilot_root=ROOT/args.pilots
    index=json.loads((pilot_root/"checkpoint_index.json").read_text())
    if not index["pass"] or index["stage"] != "pilot": raise ValueError("Audited integration pilots required")
    policies,meta={},{}
    for entry in index["checkpoints"]:
        path=pilot_root/entry["checkpoint_path"]
        if file_hash(path)!=entry["checkpoint_sha256"]: raise ValueError("Checkpoint hash changed")
        pid=entry["run_id"];policies[pid],meta[pid]=load_checkpoint(path,spec["precision"])
    provenance["checkpoint_index_sha256"]=file_hash(pilot_root/"checkpoint_index.json")
    if args.mode == "interop":
        if output.exists(): raise ValueError("Fresh interop output required")
        pairs=[]
        for c in [cases[0], next(c for c in cases if c["task_id"]=="squad_qa")]:
            for method in ["sink_recent","random","rl"]:
                policy=next(iter(policies.values())) if method=="rl" else None
                for schedule in ["early_drop","late_drop"]:
                    left=run(model,tok,c,schedule,method,policy,profile=True)
                    right=run_episode(model,tok,c,schedule,method,policy)
                    fields=["prediction_raw","prefix_kept_positions","random_case_seed","context_hash","generated_token_ids"]
                    pair={"case_id":c["case_id"],"task_id":c["task_id"],"method":method,"schedule":schedule,
                          "matches":{f:left[f]==right[f] for f in fields}}
                    if not all(pair["matches"].values()): raise RuntimeError("T1/T3 evaluation diverged")
                    pairs.append(pair)
        native=[]
        for i in range(3):
            c,_=synthetic(tok,"validation",i,cue=True)
            for pid,policy in policies.items():
                for schedule in ["early_drop","late_drop"]:
                    old=t2_run(model,tok,c,schedule,"rl",policy,history_features=policy.history_features,forward_fn=forward)[0]
                    new=run(model,tok,c,schedule,"rl",policy)
                    ok=old["prefix_kept_positions"]==new["prefix_kept_positions"]
                    native.append({"case_id":c["case_id"],"policy_id":pid,"schedule_id":schedule,
                                   "same_prefix_positions":ok,"same_prediction":old["prediction_raw"]==new["prediction_raw"]})
                    if not ok: raise RuntimeError("Native T2/T3 prefix decisions diverged")
        write_atomic(output/"check.json",{"pass":True,"t1_t3_pairs":pairs,"native_t2_t3_pairs":native,
            "training_query_layout":"T2 native 32-token pieces; preserved", "evaluation_query_layout":"T3 whole question; preserved",
            "native_prediction_matches":sum(r["same_prediction"] for r in native),"provenance":provenance})
        print(json.dumps({"interop_pass":True,"t1_t3_pairs":len(pairs),"t2_t3_pairs":len(native)}));return
    cells=make_cells(cases,spec,tiny=args.mode=="reproduce")
    count=0;source_saved=False
    def callback(cell):
        nonlocal count,source_saved
        if not source_saved:
            for name in snapshot:
                target=output/"source"/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
            source_saved=True
        c=by_case[(cell["case_id"],cell["prompt_version"])];policy=policies.get(cell["policy_id"])
        gc.collect();torch.cuda.synchronize();torch.cuda.empty_cache()
        row=run(model,tok,c,cell["schedule_id"] or "unconstrained",cell["method_id"],policy,profile=True)
        row.update(**cell,checkpoint_id=meta.get(cell["policy_id"],{}).get("checkpoint_id"),
            checkpoint_sha256=meta.get(cell["policy_id"],{}).get("checkpoint_sha256"),
            training_setting=meta.get(cell["policy_id"],{}).get("training_setting"),
            policy_seed=meta.get(cell["policy_id"],{}).get("policy_seed"),checkpoint_role="integration_pilot" if policy else None,
            dataset_id=spec["dataset_id"],precision=spec["precision"],model_revision=MODEL_REVISION,
            source_sha256=digest(snapshot),case_manifest_id=spec["cases_sha256"],run_config_id=digest(spec),
            code_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip())
        label=by_label[(c["case_id"],c["prompt_version"])]
        row.update(score(c["task_id"],row["prediction_raw"],label["gold_aliases"]))
        count+=1
        if count%12==0: print(json.dumps({"completed":count,"expected":len(cells)}),flush=True)
        return row
    ledger,completion=execute(output,cells,provenance,callback,args.resume)
    if snapshot!=sources():raise RuntimeError("Source changed during queue")
    print(json.dumps(completion),flush=True)
    if not completion["pass"]:raise RuntimeError("Failed cells remain")


if __name__=="__main__":main()
