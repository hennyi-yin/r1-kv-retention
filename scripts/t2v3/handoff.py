"""Audit real v3 checkpoint matrices; CPU fixtures never count as GPU experiments."""
import json
import pickle
from pathlib import Path
from t2.protocol import digest
from t2v2.training import file_hash
from .contract import VERSION,matrix,validate
from .training import load_policy


def audit(config_dir,runs_dir,stage="main"):
    paths=sorted(Path(config_dir).glob(f"v3-{stage}-*.json"))
    expected=matrix(stage)
    expected_pairs={(c["regime"],c["policy_seed"]) for c in expected}
    configs=[validate(json.loads(p.read_text(encoding="utf-8"))) for p in paths]
    if any(c["stage"]!=stage for c in configs):raise ValueError("Config stage differs from index stage")
    if len(configs)!=len(expected) or {(c["regime"],c["policy_seed"]) for c in configs}!=expected_pairs:
        raise ValueError("Missing/duplicate configuration setting-seed coverage")
    shared=[{k:v for k,v in c.items() if k not in ["run_id","regime","policy_seed","action_seed"]} for c in configs]
    if any(c!=shared[0] for c in shared):raise ValueError("Training budgets or feature protocols differ")
    rows=[];identities=set()
    for config in configs:
        folder=Path(runs_dir)/config["run_id"]
        row={"run_id":config["run_id"],"checkpoint_id":config["run_id"]+"-best",
             "training_setting":config["regime"],"policy_seed":config["policy_seed"],"status":"missing","issues":[]}
        if folder.exists():
            try:
                manifest=json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
                integrity=json.loads((folder/"integrity.json").read_text(encoding="utf-8"))
                if manifest["status"]!="complete" or manifest["config_sha256"]!=digest(config):raise ValueError("Incomplete/config mismatch")
                backend=manifest["backend"]
                if not integrity["real_model"] or backend.get("mock_NOT_LLM") or backend["backend"]!="qwen_cuda":
                    raise ValueError("CPU/mock results are not real main experiments")
                if not integrity["pass"] or not integrity["projection_unchanged"] or integrity["training_generated_tokens"]!=0:
                    raise ValueError("Integrity/proxy-only invariant failed")
                for name,sha in manifest["artifact_sha256"].items():
                    if file_hash(folder/name)!=sha:raise ValueError("Artifact hash mismatch: "+name)
                policy,data=load_policy(folder/"best.pt",expected_backend=backend)
                _,final=load_policy(folder/"final.pt",expected_backend=backend)
                if data["config_sha256"]!=digest(config) or data["source"]!=manifest["source"] or final["completed_updates"]!=config["updates"]:
                    raise ValueError("Checkpoint provenance/update mismatch")
                vals=[json.loads(s) for s in (folder/"validation.jsonl").read_text(encoding="utf-8").splitlines()][1:]
                chosen=max(vals,key=lambda r:r["score"])
                if data["completed_updates"]!=chosen["update"] or data["best_validation"]!=chosen["score"]:
                    raise ValueError("Best checkpoint is not validation-only selection")
                episodes=[json.loads(s) for s in (folder/"episodes.jsonl").read_text(encoding="utf-8").splitlines()]
                count=config["updates"]*config["cases_per_update"]*config["group_size"]
                if [r["episode_index"] for r in episodes]!=list(range(count)) or any(r["split"]!="train" for r in episodes):
                    raise ValueError("Episode coverage or split contamination")
                if any(r["generated_tokens"] or r["reward_is_EM"] for r in episodes):raise ValueError("Proxy training mislabelled")
                identities.add(digest({"backend":backend,"source":manifest["source"],"bank":manifest["case_bank_sha256"],"projection":data["projection_sha256"]}))
                row.update(status="complete",checkpoint_path=str((folder/"best.pt").resolve()),
                    checkpoint_sha256=file_hash(folder/"best.pt"),config_sha256=digest(config),
                    selection_update=data["completed_updates"],selection_metric="strict_generated_code_EM",backend=backend)
            except (ValueError,KeyError,OSError,RuntimeError,EOFError,pickle.UnpicklingError) as error:
                row.update(status="incomplete_or_invalid",issues=[str(error)])
        rows.append(row)
    return {"schema_version":VERSION,"stage":stage,"expected":len(expected),"checkpoints":rows,
        "complete_real_runs":sum(r["status"]=="complete" for r in rows),
        "consistent_environment_source_bank_projection":len(identities)<=1,
        "pass":all(r["status"]=="complete" for r in rows) and len(identities)<=1}
