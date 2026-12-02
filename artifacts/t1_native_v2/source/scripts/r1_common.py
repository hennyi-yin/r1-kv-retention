"""Model loading and result logging for the standalone R1 pilot."""

import hashlib
import json
import os
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
MODEL_ID = "Qwen/Qwen3-1.7B"
MODEL_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"


def runtime_device():
    device = os.environ.get("R1_DEVICE", "cuda")
    if device not in ["cuda", "mps"]:
        raise ValueError("R1_DEVICE must be cuda or mps")
    return device


def runtime_precision():
    precision = os.environ.get("R1_PRECISION", "bf16")
    if precision not in ["bf16", "fp16"]:
        raise ValueError("R1_PRECISION must be bf16 or fp16")
    return precision


def runtime_dtype():
    return torch.bfloat16 if runtime_precision() == "bf16" else torch.float16


def synchronize():
    if runtime_device() == "cuda":
        torch.cuda.synchronize()
    else:
        torch.mps.synchronize()


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def append(path, obj):
    with Path(path).open("a", encoding="utf-8") as file:
        file.write(json.dumps(obj, ensure_ascii=False) + "\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load():
    torch.set_num_threads(6)
    device = runtime_device()
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable")
    if device == "cuda" and runtime_precision() == "bf16" and torch.cuda.get_device_capability()[0] < 8:
        raise RuntimeError("Native CUDA BF16 needs compute capability >= 8; select fp16 on T4")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Apple MPS GPU is unavailable in this execution environment.")
    local_path = os.environ.get("R1_MODEL_DIR")
    if local_path:
        model_source = Path(local_path).expanduser().resolve(strict=True)
        source_kwargs = {"local_files_only": True}
    else:
        model_source = MODEL_ID
        source_kwargs = {"revision": MODEL_REVISION}
    tokenizer = AutoTokenizer.from_pretrained(
        model_source, padding_side="left", **source_kwargs
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_source, torch_dtype=runtime_dtype(), attn_implementation="sdpa",
        **source_kwargs,
    ).to(device)
    return model.eval().requires_grad_(False), tokenizer


def metadata(precision):
    local_override = bool(os.environ.get("R1_MODEL_DIR"))
    return {
        "precision": precision,
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name() if runtime_device() == "cuda" else "Apple MPS",
        "device": runtime_device(),
        "model_id": MODEL_ID,
        "model_revision": None if local_override else MODEL_REVISION,
        "local_model_override": local_override,
        "common_sha256": sha(__file__),
    }
