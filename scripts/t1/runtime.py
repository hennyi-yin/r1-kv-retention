"""T1 input validation and shared inference wrapper (labels stay outside runtime)."""
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from r1_common import MODEL_ID, MODEL_REVISION
from t2v2.runtime import run as shared_run
from t2v2.tasks import score
from .schedules import digest, standard_plans, validate_plan

VERSION = "t1-prefix-runtime-v1"


def content_hash(case):
    return digest({key: case[key] for key in ["case_id", "task_id", "split", "prefix_ids", "query_ids", "decode"]})


def validate_case(case, allow_final=False):
    if case.get("split") not in (["train", "validation", "final"] if allow_final else ["train", "validation"]):
        raise ValueError("Final split requires explicit --allow-final and a frozen manifest")
    if not isinstance(case.get("case_id"), str) or not case["case_id"] or case.get("task_id") not in ["synthetic_code", "squad_qa"]:
        raise ValueError("Invalid case identity or task")
    for key in ["prefix_ids", "query_ids"]:
        if not isinstance(case.get(key), list) or not case[key] or any(type(t) is not int or t < 0 for t in case[key]):
            raise ValueError("Tokenized prefix and query are required")
    decode = case.get("decode", {})
    if decode.get("strategy") != "greedy" or type(decode.get("max_new_tokens")) is not int or not 1 <= decode["max_new_tokens"] <= 32:
        raise ValueError("Unsupported decoding settings")
    if case["task_id"] == "synthetic_code" and decode["max_new_tokens"] != 12:
        raise ValueError("Synthetic decode cap must be 12")
    if not isinstance(decode.get("stop_token_ids"), list) or any(type(t) is not int or t < 0 for t in decode["stop_token_ids"]):
        raise ValueError("Invalid stop tokens")
    return case


def validate_labels(cases, labels):
    case_keys = [(c["case_id"], c["task_id"], c["split"]) for c in cases]
    label_keys = [(l["case_id"], l["task_id"], l["split"]) for l in labels]
    if len(set(case_keys)) != len(case_keys) or len(set(label_keys)) != len(label_keys) or set(case_keys) != set(label_keys):
        raise ValueError("Duplicate or unmatched case/label keys")
    by_key = dict(zip(label_keys, labels))
    for case, key in zip(cases, case_keys):
        label = by_key[key]
        if "context_hash" in label:
            # Explicitly support both published serialization conventions.
            spaced = hashlib.sha256(str(case["prefix_ids"]).encode()).hexdigest()
            if label["context_hash"] not in [spaced, digest(case["prefix_ids"])]:
                raise ValueError("Case content does not match its label hash")
        if "evidence_token_span" in label:
            start, end = label["evidence_token_span"]
            if not 0 <= start < end <= len(case["prefix_ids"]):
                raise ValueError("Evidence span outside prefix")
        score("", label["gold_aliases"], case["task_id"])
    return {c["case_id"]: by_key[k] for c, k in zip(cases, case_keys)}


def forward(model, ids, cache, old_positions, new_positions, visible=None):
    key_positions = torch.cat([old_positions, new_positions])
    allowed = key_positions[None, :] <= new_positions[:, None]
    if visible is not None:
        allowed &= visible[None, :]
    dtype = next(model.parameters()).dtype
    mask = torch.zeros(allowed.shape, device=ids.device, dtype=dtype).masked_fill(~allowed, torch.finfo(dtype).min)[None, None]
    with torch.no_grad():
        out = model(input_ids=ids[None], past_key_values=cache, position_ids=new_positions[None],
                    cache_position=new_positions, attention_mask=mask, use_cache=True)
    return out, key_positions


def load_model(precision="bf16", model_dir=None):
    if precision not in ["bf16", "fp16"] or not torch.cuda.is_available():
        raise RuntimeError("T1 real-model queue requires CUDA and BF16 or FP16")
    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("Native BF16 unsupported")
    torch.set_num_threads(6)
    source = str(model_dir) if model_dir else MODEL_ID
    kwargs = {"local_files_only": True} if model_dir else {"revision": MODEL_REVISION}
    tok = AutoTokenizer.from_pretrained(source, **kwargs)
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    model = AutoModelForCausalLM.from_pretrained(source, torch_dtype=dtype, attn_implementation="sdpa", **kwargs).cuda()
    return model.eval().requires_grad_(False), tok


def run(model, tokenizer, case, schedule_id, method_id, policy=None, capacity_plan=None,
        synchronized_timing=False, allow_final=False, baseline_seed=814, train=False,
        generator=None):
    validate_case(case, allow_final)
    rows = validate_plan(capacity_plan, len(case["prefix_ids"])) if capacity_plan is not None else standard_plans(len(case["prefix_ids"]))[schedule_id]
    row, logp, entropy = shared_run(model, tokenizer, case, schedule_id, method_id, policy,
        train=train, generator=generator, baseline_seed=baseline_seed,
        forward_fn=forward, synchronized_timing=synchronized_timing, capacity_plan=rows)
    row.update(runtime_version=VERSION, run_status="success", input_sha256=content_hash(case),
               schedule_sha256=digest(rows), prefix_capacity_only=True,
               policy_calls=sum("entropy" in e for e in row["action_events"]))
    row["peak_incremental_gpu_allocated_bytes"] = (row["peak_gpu_allocated_bytes"]-row["base_gpu_allocated_bytes"]
                                                   if row["base_gpu_allocated_bytes"] is not None else None)
    if row["query_policy_calls"] or row["query_evictions"]:
        raise RuntimeError("Prefix freeze violated")
    return row, logp, entropy
