"""Native T2/T3 evaluation interface; labels are scored outside the episode."""
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from r1_common import MODEL_ID, MODEL_REVISION
from t3.common import context_hash
from t3.runtime import run_episode
from .schedules import digest

VERSION = "t1-native-t2-t3-v2"


def forward(model, ids, cache, old_positions, new_positions, visible=None):
    positions = torch.cat([old_positions, new_positions])
    allowed = positions[None, :] <= new_positions[:, None]
    if visible is not None: allowed &= visible[None, :]
    dtype = next(model.parameters()).dtype
    mask = torch.zeros(allowed.shape, device=ids.device, dtype=dtype).masked_fill(~allowed, torch.finfo(dtype).min)[None,None]
    with torch.no_grad():
        out = model(input_ids=ids[None], past_key_values=cache, position_ids=new_positions[None],
                    cache_position=new_positions, attention_mask=mask, use_cache=True)
    return out, positions


def load_model(model_dir=None, precision="fp16"):
    if precision not in ["fp16", "bf16"] or not torch.cuda.is_available():
        raise RuntimeError("Native T1 runs require CUDA and fp16 or bf16")
    if precision == "bf16" and not torch.cuda.is_bf16_supported(): raise RuntimeError("BF16 unsupported")
    torch.set_num_threads(6)
    os.environ["R1_PRECISION"] = precision
    source = model_dir or MODEL_ID
    kwargs = {"local_files_only": True} if model_dir else {"revision": MODEL_REVISION}
    tok = AutoTokenizer.from_pretrained(source, **kwargs)
    model = AutoModelForCausalLM.from_pretrained(source, dtype=torch.float16 if precision == "fp16" else torch.bfloat16,
                                               attn_implementation="sdpa", **kwargs).cuda().eval().requires_grad_(False)
    return model, tok


def validate_case(case, allow_final=False):
    if case.get("split") not in (["train", "validation", "final"] if allow_final else ["train", "validation"]):
        raise ValueError("Final cases require an explicit frozen final run")
    if case.get("task_id") not in ["synthetic_code", "squad_qa", "synthetic_priority"] or not case.get("prompt_version"):
        raise ValueError("Versioned synthetic/QA input required")
    for field in ["prefix_ids", "query_ids"]:
        if not case.get(field) or any(type(x) is not int or x < 0 for x in case[field]): raise ValueError("Invalid token IDs")
    decode = case["decode"]
    if decode.get("strategy", "greedy") != "greedy" or not 1 <= decode["max_new_tokens"] <= 32:
        raise ValueError("Greedy decoding with cap <=32 required")


def run(model, tokenizer, case, schedule_id, method, policy=None, profile=False,
        capacity_plan=None, allow_final=False):
    validate_case(case, allow_final)
    row = run_episode(model, tokenizer, case, schedule_id, method, policy,
                      forward_fn=forward, profile=profile, capacity_plan=capacity_plan)
    row.update(t1_runtime_version=VERSION,
               input_sha256=digest(case), prefix_capacity_only=True,
               peak_incremental_gpu_allocated_bytes=(row["peak_gpu_allocated_bytes"]-row["base_gpu_allocated_bytes"] if row["base_gpu_allocated_bytes"] is not None else None))
    if row["context_hash"] != context_hash(case["prefix_ids"]): raise RuntimeError("Context serialization mismatch")
    return row
