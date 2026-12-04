"""V3 preparation, offline CPU smoke, fresh GPU gate, grouped training and audits."""
import argparse
import json
import os
from pathlib import Path
import sys

from t2.protocol import digest
from t2v2.training import write
from t2v3.contract import VERSION,matrix,source_identity
from t2v3.storage import TRAINER_VERSION


def prepare(output,precision):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    jobs=[c for stage in ["pilot","main","ablation","control","cpu"] for c in matrix(stage,precision)]
    for c in jobs:write(output/(c["run_id"]+".json"),c)
    result={"schema_version":VERSION,"trainer_version":TRAINER_VERSION,"status":"candidate_not_frozen","main_jobs":9,"content_ablation_jobs":3,
        "Task_U_control_jobs":3,"pilot_jobs":2,"main_updates":48,"rollouts_per_update":32,
        "main_rollouts_per_run":1536,"case_groups_per_run":384,"independent_train_context_pool":256,
        "projection_shared_across_policy_seeds":True,"final_split_open":False,"source":source_identity(),
        "jobs":[{"run_id":c["run_id"],"sha256":digest(c)} for c in jobs]}
    write(output/"manifest.json",result)
    return {k:v for k,v in result.items() if k not in ["source","jobs"]}


def real_backend(gate_path,model_dir,precision):
    import torch
    import transformers
    from t1_native import assets,sources
    from t1.runtime import load_model,forward
    from t2v3.runtime import Backend
    from t2.protocol import MODEL_REVISION
    from t2v3.execution import execution_settings
    gate=json.loads(Path(gate_path).read_text(encoding="utf-8"))
    verified=assets(model_dir)
    provenance=gate.get("provenance",{})
    if gate.get("schema_version")!=VERSION or not gate.get("pass") or gate.get("target_precision_numerics_pass") is not True:
        raise ValueError("Fresh v3 target-precision gate required; old FP32/FP16 evidence is not a BF16 pass")
    if provenance.get("source_hashes")!=sources() or provenance.get("model_assets")!=verified or provenance.get("precision")!=precision:
        raise ValueError("Stale source/model/precision gate")
    if provenance.get('execution')!=execution_settings('cuda'):
        raise ValueError('Numerical execution settings differ from the gate')
    if not torch.cuda.is_available():raise RuntimeError("Real v3 training requires the frozen CUDA environment; use cpu-smoke for fixtures")
    for key,value in {"gpu":torch.cuda.get_device_name(),"torch":str(torch.__version__),"transformers":transformers.__version__,"cuda":torch.version.cuda}.items():
        if provenance.get(key)!=value:raise ValueError("Gate environment mismatch: "+key)
    model,tok=load_model(model_dir,precision)
    identity={"backend":"qwen_cuda","precision":precision,"model_revision":MODEL_REVISION,
        "gpu":torch.cuda.get_device_name(),"torch":str(torch.__version__),"transformers":transformers.__version__,
        "verified_model_assets":verified,"gate_sha256":__import__("hashlib").sha256(Path(gate_path).read_bytes()).hexdigest()}
    return Backend(model,tok,identity,forward)


def gate(output,model_dir,precision):
    import torch,transformers
    from t1_native import assets,sources
    from t1.runtime import load_model,forward
    from r1_feasibility import engineering
    from t2v3.runtime import Backend
    from t2v3.policy import RetainerV3
    from t2v3.tasks import synthetic_priority
    from t3.runtime import run_episode
    from t2v3.execution import execution_settings
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    provenance={"source_hashes":sources(),"model_assets":assets(model_dir),"precision":precision,"execution":execution_settings('cuda'),
        "torch":str(torch.__version__),"transformers":transformers.__version__,"cuda":torch.version.cuda,
        "gpu":torch.cuda.get_device_name() if torch.cuda.is_available() else None}
    write(out/"gate.json",{"schema_version":VERSION,"pass":False,"provenance":provenance})
    model,tok=load_model(model_dir,precision)
    numeric=out/"target_precision";numeric.mkdir()
    # The existing numerical tolerances are applied to the ACTUAL requested precision.
    engineering(model,tok,numeric)
    backend=Backend(model,tok,{"backend":"qwen_cuda","precision":precision},forward)
    policy=RetainerV3().to("cuda")
    case,_=synthetic_priority(tok,"validation",0,cue=True)
    rows=[]
    for schedule in ["early_drop","late_drop"]:
        row,_,_=backend.run(case,schedule,"rl",policy,generate=False)
        if not row["generation_skipped"] or row["query_policy_calls"] or row["query_evictions"] or not row["no_resurrection"]:
            raise RuntimeError("Prefix/proxy boundary gate failed")
        rows.append(row)
        generated,_,_=backend.run(case,schedule,"rl",policy,generate=True)
        native=run_episode(model,tok,case,schedule,"rl",policy,forward_fn=forward)
        if generated["prefix_kept_positions"]!=native["prefix_kept_positions"] or generated["prediction_raw"]!=native["prediction_raw"]:
            raise RuntimeError("Target-precision T2/T3 prefix or answer agreement failed")
    if sources()!=provenance["source_hashes"]:raise RuntimeError("Source changed during gate")
    result={"schema_version":VERSION,"pass":True,"target_precision_numerics_pass":True,
        "provenance":provenance,"prefix_only_proxy_pass":True,"T2_T3_prefix_and_answer_agreement":True,
        "episode_precision":precision}
    write(out/"episodes.json",rows);write(out/"gate.json",result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    p=sub.add_parser("prepare");p.add_argument("--output",required=True);p.add_argument("--precision",choices=["bf16","fp16"],default="bf16")
    s=sub.add_parser("cpu-smoke");s.add_argument("--output",required=True);s.add_argument("--tokenizer-dir",default=os.environ.get("R1_TOKENIZER_DIR"));s.add_argument("--resume",action="store_true")
    s.add_argument('--max-updates',type=int)
    v=sub.add_parser('verify-run');v.add_argument('--run',required=True)
    g=sub.add_parser("gate");g.add_argument("--output",required=True);g.add_argument("--model-dir",default=os.environ.get("R1_MODEL_DIR"));g.add_argument("--precision",choices=["bf16","fp16"],default="bf16")
    t=sub.add_parser("train")
    for field in ["config","gate","output"]:t.add_argument("--"+field,required=True)
    t.add_argument("--model-dir",default=os.environ.get("R1_MODEL_DIR"));t.add_argument("--resume",action="store_true");t.add_argument("--max-updates",type=int)
    t.add_argument("--freeze",help="Required for main/ablation/control, after both real pilot diagnostics pass")
    e=sub.add_parser("diagnose");e.add_argument("--checkpoints",nargs="+",required=True)
    e.add_argument("--gate",required=True);e.add_argument("--output",required=True)
    e.add_argument("--model-dir",default=os.environ.get("R1_MODEL_DIR"));e.add_argument("--precision",choices=["bf16","fp16"],default="bf16")
    f=sub.add_parser("freeze")
    for field in ["configs","runs","diagnosis","output"]:f.add_argument("--"+field,required=True)
    a=sub.add_parser("audit")
    for field in ["configs","runs","output"]:a.add_argument("--"+field,required=True)
    a.add_argument("--stage",choices=["main","pilot","ablation","control"],default="main")
    c=sub.add_parser("assess-pilot");c.add_argument("--metrics",required=True)
    args=parser.parse_args()
    if args.command=="prepare":result=prepare(args.output,args.precision)
    elif args.command=="cpu-smoke":
        import torch
        from transformers import AutoTokenizer
        from t2v3.cpu_backend import CPUFixture
        from t2v3.training import train
        if not args.tokenizer_dir:raise ValueError("Pass a LOCAL pinned tokenizer snapshot; CPU smoke never downloads model assets")
        torch.set_num_threads(1)
        tok=AutoTokenizer.from_pretrained(args.tokenizer_dir,local_files_only=True)
        result=train(matrix("cpu")[0],CPUFixture(tok),args.output,resume=args.resume,max_updates=args.max_updates)
        result={"scope":"CPU plumbing fixture only; no Qwen inference or research EM","result":result,"real_experiments_completed":0}
        write(Path(args.output)/"CPU_SCOPE.json",result)
    elif args.command=="gate":
        os.environ["R1_DEVICE"]="cuda";os.environ["R1_PRECISION"]=args.precision
        result=gate(args.output,args.model_dir,args.precision)
    elif args.command=="train":
        from t2v3.training import train
        from t2v3.contract import validate
        config=validate(json.loads(Path(args.config).read_text(encoding="utf-8")))
        if config["stage"] in ["main","ablation","control"]:
            from t2v3.freeze import verify
            if not args.freeze:raise ValueError("Pass the reviewed training freeze for main/ablation/control jobs")
            verify(args.freeze,config,args.gate)
        os.environ["R1_DEVICE"]="cuda";os.environ["R1_PRECISION"]=config["precision"]
        result=train(config,real_backend(args.gate,args.model_dir,config["precision"]),args.output,args.resume,args.max_updates)
    elif args.command=="diagnose":
        from t2v3.evaluation import diagnose
        os.environ["R1_DEVICE"]="cuda";os.environ["R1_PRECISION"]=args.precision
        result=diagnose(args.checkpoints,real_backend(args.gate,args.model_dir,args.precision),args.output)
    elif args.command=="freeze":
        from t2v3.freeze import create
        result=create(args.configs,args.runs,args.diagnosis,args.output)
    elif args.command=="audit":
        from t2v3.handoff import audit
        result=audit(args.configs,args.runs,args.stage);write(args.output,result)
    elif args.command=='verify-run':
        from t2v3.audit import verify_run
        verified=verify_run(args.run)
        result={'trainer_version':TRAINER_VERSION,'artifact_and_semantic_checks_pass':True,
                'real_model':verified['integrity']['real_model'],'integrity':verified['integrity']}
    else:
        from t2v3.acceptance import assess_pilot
        result=assess_pilot(json.loads(Path(args.metrics).read_text(encoding="utf-8")))
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if args.command=="audit" and not result["pass"]:sys.exit(2)


if __name__=="__main__":main()
