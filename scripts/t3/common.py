"""Shared constants, hashing, JSONL I/O and pinned model/tokenizer loading for T3."""

import gzip
import hashlib
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "Qwen/Qwen3-1.7B"
MODEL_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
DEFAULT_MODEL_DIR = ROOT / "models" / "Qwen3-1.7B-70d244c"

PREFIX_TOKENS = 1024
CHUNK_TOKENS = 64
BLOCK_TOKENS = 16
SINK_TOKENS = 8
RECENT_WINDOW = 48

SPLIT_SEED_START = {"train": 51000, "validation": 52000, "final": 53000}
HISTORICAL_PILOT_SEEDS = list(range(31000, 31012)) + list(range(41000, 41032))

RUNTIME_VERSION = "t3-prefix-only-v1"
SYN_SCORER = "t3-strict-code-v1"
QA_SCORER = "t3-squad-em-v1"


def canonical_json(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def context_hash(token_ids):
    """SHA-256 of the compact JSON integer array, e.g. ``[1,2,3]``."""
    return "sha256:" + sha256_text(json.dumps([int(i) for i in token_ids], separators=(",", ":")))


def obj_hash(obj):
    return "sha256:" + sha256_text(canonical_json(obj))


def _open(path, mode):
    path = Path(path)
    if path.suffix == ".gz":
        if mode == "w":  # byte-reproducible archives: no timestamp or file name in the header
            import io
            handle = path.open("wb")
            raw = gzip.GzipFile(filename="", mode="wb", fileobj=handle, mtime=0)
            raw.myfileobj = handle  # closed together with the GzipFile
            return io.TextIOWrapper(raw, encoding="utf-8", newline="\n")
        return gzip.open(path, mode + "t", encoding="utf-8", newline="\n")
    return path.open(mode, encoding="utf-8", newline="\n")


def read_jsonl(path):
    with _open(path, "r") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _open(path, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def append_jsonl(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()


def dump_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def git_state():
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    status = run("status", "--porcelain", "--", "scripts", "configs")
    return {"commit": run("rev-parse", "HEAD"), "dirty_tracked_sources": bool(status)}


def source_hashes():
    files = sorted((ROOT / "scripts" / "t3").glob("*.py")) + [ROOT / "scripts" / "t3_run.py", ROOT / "scripts" / "r1_feasibility.py"]
    # Native evaluation imports the T2 loader/config/model structure. Resume
    # must bind these dependencies as well as the T3 episode implementation.
    files += sorted((ROOT/"scripts/t2").glob("*.py"))+sorted((ROOT/"scripts/t2v2").glob("*.py"))+[ROOT/"scripts/r1_common.py"]
    files += sorted((ROOT/"scripts/t2v3").glob("*.py"))
    files += sorted((ROOT/"scripts/t1").glob("*.py"))
    return {str(p.relative_to(ROOT)).replace("\\", "/"): sha256_file(p) for p in files if p.exists()}


def model_dir():
    return Path(os.environ.get("R1_MODEL_DIR", DEFAULT_MODEL_DIR)).expanduser().resolve()


def load_tokenizer():
    from transformers import AutoTokenizer
    path = model_dir()
    if path.is_dir():
        return AutoTokenizer.from_pretrained(path, local_files_only=True)
    return AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)


def tokenizer_identity(tokenizer):
    return {"model_id": MODEL_ID, "revision": MODEL_REVISION,
            "chat_template_sha256": sha256_text(tokenizer.chat_template or ""),
            "vocab_size": len(tokenizer)}


def load_model(device="cuda", precision="bf16"):
    import torch
    from transformers import AutoModelForCausalLM
    if precision not in ["bf16", "fp16"]:
        raise ValueError("Precision must be bf16 or fp16")
    if device == "cuda" and (not torch.cuda.is_available() or (precision == "bf16" and not torch.cuda.is_bf16_supported())):
        raise RuntimeError("Requested CUDA precision is unavailable")
    os.environ["R1_PRECISION"] = precision
    path = model_dir()
    kwargs = {"local_files_only": True} if path.is_dir() else {"revision": MODEL_REVISION}
    source = path if path.is_dir() else MODEL_ID
    model = AutoModelForCausalLM.from_pretrained(source, torch_dtype=torch.bfloat16 if precision == "bf16" else torch.float16,
                                                 attn_implementation="sdpa", **kwargs).to(device)
    return model.eval().requires_grad_(False)


def model_identity():
    """Weights are identified by the pinned revision plus local file hashes."""
    path = model_dir()
    files = {}
    if path.is_dir():
        for p in sorted(path.glob("*.safetensors")) + sorted(path.glob("*.json")):
            files[p.name] = sha256_file(p)
    return {"model_id": MODEL_ID, "revision": MODEL_REVISION, "local_dir": path.is_dir(), "file_sha256": files}
