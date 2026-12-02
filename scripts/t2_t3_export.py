"""Add T3 join/provenance fields to immutable v2 rollout records, without rescoring."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from t2v2.training import file_hash, load_policy
from t2v2.tasks import scorer_version


def export(episodes, checkpoint, output, run_id, base_commit, labels=None):
    if not re.fullmatch(r"[0-9a-f]{40}",base_commit):
        raise ValueError("Record the actual execution base Git commit, with source hashes separately")
    _,data=load_policy(checkpoint)
    config,backend=data["config"],data["backend"]
    records=[json.loads(s) for s in Path(episodes).read_text(encoding="utf-8").splitlines()]
    label_map={}
    if labels is not None:
        for label in [json.loads(s) for s in Path(labels).read_text(encoding="utf-8").splitlines()]:
            key=(label["task_id"],label["split"],label["case_id"])
            if key in label_map:raise ValueError("Duplicate label metadata")
            label_map[key]=label
    output=Path(output)
    if output.exists():raise FileExistsError("Do not overwrite an exported result")
    rows,keys=[],set()
    for record in records:
        if record["schema_version"]!=config["schema_version"] or record["split"]=="final":
            raise ValueError("Only audited v2 development data are exported here")
        method=record["method_id"]
        is_policy=method in ["rl","untrained"]
        selected=Path(checkpoint).parent/"initial.pt" if method=="untrained" else Path(checkpoint)
        checkpoint_id=file_hash(selected) if is_policy else None
        setting=config["regime"] if is_policy else None
        if "training_setting" in record and record["training_setting"]!=setting:
            raise ValueError("Training setting conflicts with checkpoint")
        label=label_map.get((record["task_id"],record["split"],record["case_id"]),{})
        if label.get("context_hash",record["context_hash"])!=record["context_hash"]:
            raise ValueError("Label metadata context mismatch")
        natural=record["task_id"]=="squad_qa"
        expected_scorer=scorer_version(record["task_id"])
        recorded_scorer=record.get("scorer_version")
        if (natural and recorded_scorer != expected_scorer) or (recorded_scorer is not None and recorded_scorer != expected_scorer):
            raise ValueError("Missing or conflicting scorer_version; export never rescores or relabels unknown scores")
        if record.get("reward") not in [0, 1]:
            raise ValueError("A binary scored reward is required before export")
        if record.get("prompt_version") and label.get("prompt_version") and record["prompt_version"] != label["prompt_version"]:
            raise ValueError("Record and label prompt_version conflict")
        prompt_version=record.get("prompt_version") or label.get("prompt_version")
        if natural and not prompt_version:
            raise ValueError("Natural QA export needs its actual prompt_version; provide --labels metadata")
        if not natural and prompt_version and prompt_version != config["prompt_version"]:
            raise ValueError("Synthetic prompt_version conflicts with checkpoint config")
        row={**record,"run_id":run_id,"checkpoint_id":checkpoint_id,
             "training_setting":setting,"policy_seed":config["policy_seed"] if is_policy else None,
             "baseline_seed":record.get("baseline_seed") if method=="random" else None,
             "code_commit":base_commit,"code_source":record.get("code_source",data["source"]),
             "policy_source":data["source"],
             "exporter_sha256":file_hash(__file__),"model_revision":config["model_revision"],
             "case_manifest_id":record.get("case_manifest_id",data["case_bank_sha256"]),
             "run_config_id":record.get("run_config_id",data["config_sha256"]),
             "prompt_version":prompt_version or config["prompt_version"],
             "scorer_version":expected_scorer,"backend":backend,
             "git_commit_alone_is_insufficient":True}
        key=tuple(row.get(k) for k in ["task_id","split","case_id","schedule_id","method_id","checkpoint_id","baseline_seed"])
        if key in keys:raise ValueError("Duplicate successful episode join key")
        keys.add(key);rows.append(row)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows), encoding="utf-8")
    return {"rows":len(rows),"episodes_sha256":file_hash(episodes),"checkpoint_sha256":file_hash(checkpoint),
            "output_sha256":file_hash(output),"base_commit":base_commit,"rescored":False,
            "labels_metadata_sha256":file_hash(labels) if labels is not None else None}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ["episodes","checkpoint","output","run-id","base-commit"]:parser.add_argument("--"+name,required=True)
    parser.add_argument("--labels",help="Optional label JSONL for task-specific prompt provenance; required if natural QA rows lack prompt_version")
    a=parser.parse_args()
    print(json.dumps(export(a.episodes,a.checkpoint,a.output,a.run_id,a.base_commit,a.labels),indent=2))
