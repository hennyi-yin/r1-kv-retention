"""V3 candidates: 9 Task P main + 3 content ablations + 3 Task U controls."""
import hashlib
import math
from pathlib import Path
import random

from t2.protocol import MODEL_REVISION, POLICY_SEEDS, REGIMES, digest
from .features import FEATURES, PROJECTION_SEED

VERSION = "t2-t3-prefix-v3"
PROXY_VERSION = "all-askable-spans-full-survival-v1"


def matrix(stage="main", precision="bf16"):
    if stage not in ["pilot","main","ablation","control","cpu"]:
        raise ValueError("Unknown stage")
    regimes = REGIMES if stage=="main" else (["fixed","shock"] if stage=="pilot" else ["shock"] if stage=="ablation" else ["fixed"])
    seeds = POLICY_SEEDS[:1] if stage in ["pilot","cpu"] else POLICY_SEEDS
    updates = 4 if stage=="cpu" else 12 if stage=="pilot" else 48
    return [{"schema_version":VERSION,"stage":stage,"run_id":f"v3-{stage}-{regime}-s{seed}",
             "task_id":"synthetic_code" if stage=="control" else "synthetic_priority",
             "regime":regime,"policy_seed":seed,"action_seed":seed+70000,
             "data_seed":93002,"schedule_seed":93001,"projection_seed":PROJECTION_SEED,
             "updates":updates,"cases_per_update":2 if stage=="cpu" else 8,"group_size":4,
             "train_pool_size":8 if stage=="cpu" else 256,
             "validation_cases":2 if stage=="cpu" else 24,"validation_every_updates":2 if stage=="cpu" else 8,
             "validation_schedules":["fixed_448","id_shock"],"learning_rate":.003,
             "entropy_coefficient":.003,"grad_clip":1.,"group_baseline":"leave_one_out",
             "content_features":stage!="ablation","history_features":True,
             "features":FEATURES,"value_dim":128,"content_layer":14,
             "precision":"fp32" if stage=="cpu" else precision,
             "model_revision":MODEL_REVISION,"prefix_tokens":1024,
             "proxy_reward_version":PROXY_VERSION,"validation_metric":"strict_generated_code_EM",
             "environment_contract":"prefix-freeze-no-query-eviction-v3"}
            for regime in regimes for seed in seeds]


def validate(config):
    reference=matrix(config.get("stage"))[0]
    if set(config)!=set(reference):raise ValueError("Unexpected/missing v3 config fields")
    for field in ["schema_version","features","value_dim","content_layer","model_revision","prefix_tokens",
                  "proxy_reward_version","validation_metric","environment_contract","group_baseline","projection_seed"]:
        if config[field]!=reference[field]:raise ValueError("Incompatible v3 contract: "+field)
    if config["task_id"] not in ["synthetic_priority","synthetic_code"] or config["regime"] not in REGIMES:
        raise ValueError("Invalid task/training regime")
    for key in ["updates","cases_per_update","group_size","train_pool_size","validation_cases","validation_every_updates"]:
        if type(config[key]) is not int or config[key]<1:raise ValueError("Positive integer required: "+key)
    if config["group_size"]<2:raise ValueError("Leave-one-out needs at least two rollouts per case")
    if config["updates"]*config["cases_per_update"]%4:raise ValueError("Group count must balance the 1:3 capacity mixture")
    if config["train_pool_size"]>1000 or config["validation_cases"]>1000:raise ValueError("Split namespace exhausted")
    if config["validation_schedules"]!=["fixed_448","id_shock"]:raise ValueError("OOD timing cannot select checkpoints")
    for field in ["content_features","history_features"]:
        if type(config[field]) is not bool:raise ValueError("Boolean ablation mask required")
    if config["precision"] not in (["fp32"] if config["stage"]=="cpu" else ["bf16","fp16"]):
        raise ValueError("CPU fixtures and model precision must be distinct")
    for field in ["learning_rate","entropy_coefficient","grad_clip"]:
        if not math.isfinite(config[field]) or config[field]<(0 if field=="entropy_coefficient" else 1e-20):
            raise ValueError("Invalid optimizer parameter")
    for field in ["policy_seed","action_seed","data_seed","schedule_seed","projection_seed"]:
        if type(config[field]) is not int or config[field]<0:raise ValueError("Invalid seed")
    if config["stage"]=="ablation" and config["content_features"]:raise ValueError("Content ablation must mask content in train and eval")
    if config["stage"]=="control" and (config["task_id"]!="synthetic_code" or config["regime"]!="fixed"):
        raise ValueError("Task U control must be fixed-budget")
    if Path(config["run_id"]).name!=config["run_id"] or config["run_id"] in ["",".",".."]:raise ValueError("Invalid run ID")
    return config


def group_stream(config):
    n=config["updates"]*config["cases_per_update"]
    indices=[];epoch=0
    while len(indices)<n:
        batch=list(range(config["train_pool_size"]))
        random.Random(config["data_seed"]+epoch).shuffle(batch)
        indices.extend(batch);epoch+=1
    if config["regime"]=="fixed":plans=["fixed_448"]*n
    elif config["regime"]=="shock":plans=["id_shock"]*n
    else:
        plans=["fixed_256"]*(n//4)+["fixed_512"]*(3*n//4)
        random.Random(config["schedule_seed"]).shuffle(plans)
    return list(zip(indices[:n],plans))


def source_identity():
    root=Path(__file__).resolve().parents[2]
    files=[p for folder in ["t2","t2v2","t2v3","t1","t3"] for p in sorted((root/"scripts"/folder).glob("*.py"))]
    files += [root/"scripts"/name for name in ["r1_common.py","r1_feasibility.py","t2v3_run.py","t1_native.py","t3_run.py","t3_taskp.py"]]
    return {p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.exists()}
