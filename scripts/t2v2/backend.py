"""Pinned real-model backend and a v2-specific engineering gate."""
import json
from pathlib import Path
import os

from t2.policy import Retainer
from t2.protocol import MODEL_REVISION
from .contract import VERSION, source_identity
from .runtime import run
from .tasks import synthetic
from .training import write


class Backend:
    def __init__(self, gate=None, unchecked=False):
        from r1_common import load, metadata, runtime_device, runtime_precision
        if os.environ.get("R1_MODEL_DIR"):
            raise ValueError("Use the pinned verified snapshot, not an unchecked model override")
        if not unchecked:
            data = json.loads(Path(gate).read_text(encoding="utf-8"))
            if data.get("schema_version") != VERSION or data.get("source") != source_identity() or not data.get("pass"):
                raise ValueError("Stale, legacy or invalid prefix-only gate")
            if data["device"] != runtime_device() or data["precision"] != runtime_precision():
                raise ValueError("Gate device/precision mismatch")
        self.model, self.tokenizer = load()
        self.identity = {"backend": "qwen_"+runtime_device(), **metadata(runtime_precision()),
                         "environment_contract": "prefix-freeze-no-query-eviction-v2"}

    def run(self, case, schedule, method, policy=None, **kwargs):
        return run(self.model, self.tokenizer, case, schedule, method, policy, **kwargs)


def gate(output):
    import torch
    from r1_common import runtime_device, runtime_precision
    from r1_feasibility import engineering
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    source = source_identity()
    backend = Backend(unchecked=True)
    engineering(backend.model, backend.tokenizer, output)
    torch.manual_seed(7917)
    policy = Retainer().to(next(backend.model.parameters()).device)
    policy.action_diagnostics = None
    case, label = synthetic(backend.tokenizer, "validation", 0, cue=True)
    results = []
    for schedule, method in [("early_drop", "rl"), ("late_drop", "rl"), ("fixed_448", "full_cache")]:
        row, _, _ = backend.run(case, schedule, method, policy)
        if row["query_evictions"] or row["query_policy_calls"] or not row["no_resurrection"]:
            raise RuntimeError("Prefix freeze failed")
        if method != "full_cache" and any(t["resident_tokens_after_append"]>t["capacity"] or
                t["resident_tokens_before_append"]>t["capacity"] for t in row["prefix_trace"]):
            raise RuntimeError("Prefix capacity exceeded")
        results.append(row)
    if results[0]["schedule_stats"] != results[1]["schedule_stats"]:
        raise RuntimeError("Unmatched timing budgets")
    if source != source_identity():
        raise RuntimeError("Source changed during gate")
    result = {"schema_version": VERSION, "source": source, "pass": True,
              "device": runtime_device(), "precision": runtime_precision(),
              "model_revision": MODEL_REVISION, "prefix_freeze_pass": True,
              "probe_prompt_version": case["prompt_version"],
              "full_query_decode_cap": False,
              "review_status": "automated_checks_pending_T1_review",
              "probe_seconds": [r["timings_ms"]["total"]/1000 for r in results]}
    write(output/"gate.json", result)
    (output/"episodes.jsonl").write_text("".join(json.dumps(r)+"\n" for r in results), encoding="utf-8")
    return result
