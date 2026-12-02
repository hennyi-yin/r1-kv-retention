"""Real CUDA adapter and explicitly non-LLM physical-tensor diagnostic."""
import hashlib
from types import SimpleNamespace
import random
import time
import torch
from .eviction import evict
from .protocol import MODEL_REVISION, chunk_plan, schedule_stats, digest


def parameter_hash(module):
    h = hashlib.sha256()
    for name, param in module.named_parameters():
        h.update(name.encode())
        h.update(param.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


class TensorDiagnostic:
    """No language model, no language scorer; target-token survival reward only."""
    name = "tensor_diagnostic_NOT_LLM"
    device = "cpu"

    def __init__(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(314159)
            self.model = torch.nn.Linear(2, 2).eval().requires_grad_(False)
        self.identity = {"backend": self.name, "model_revision": None,
                         "quality_metric": "symbolic_target_survival_NOT_EM"}

    def run(self, task, schedule, policy, train, generator, history_features, method="policy"):
        cache = SimpleNamespace(layers=[SimpleNamespace(
            keys=torch.empty(1, 2, 0, 4), values=torch.empty(1, 2, 0, 4))])
        pos = torch.empty(0, dtype=torch.long)
        data_generator = torch.Generator().manual_seed(task["task_seed"])
        keys = torch.randn(1, 2, 704, 4, generator=data_generator)
        values = torch.randn(1, 2, 704, 4, generator=data_generator)
        rng = random.Random(task["task_seed"])
        plan = chunk_plan(704, schedule)
        logs, entropies, trace = [], [], []
        deleted, previous_cap = set(), 512
        for row in plan:
            cap = row["capacity"]
            if method != "full":
                pos, lp, en, drop = evict(cache, pos, cap, method, policy, train,
                                         rng, cap - previous_cap, generator, history_features)
                logs.extend(lp); entropies.extend(en); deleted.update(drop)
            before = len(pos)
            layer = cache.layers[0]
            layer.keys = torch.cat([layer.keys, keys[:, :, row["start"]:row["end"]]], dim=2)
            layer.values = torch.cat([layer.values, values[:, :, row["start"]:row["end"]]], dim=2)
            pos = torch.cat([pos, torch.arange(row["start"], row["end"])])
            if method != "full":
                pos, lp, en, drop = evict(cache, pos, cap, method, policy, train,
                                         rng, cap - previous_cap, generator, history_features)
                logs.extend(lp); entropies.extend(en); deleted.update(drop)
            if deleted.intersection(pos.tolist()):
                raise RuntimeError("Evicted positions resurrected")
            if method != "full" and (before > cap or len(pos) > cap):
                raise RuntimeError("Resident capacity violated")
            trace.append({**row, "resident": len(pos), "before_forward_resident": before})
            previous_cap = cap
        target = 64 + task["target_index"] * 16
        reward = float(target in pos.tolist())
        record = {"reward": reward, "correct": bool(reward), "trace": trace,
                  "decision_count": len({p // 16 for p in deleted}), "no_resurrection": True,
                  "context_tokens": 704, "schedule_stats": schedule_stats(plan),
                  "task_hash": digest(task), "backend": self.name}
        return reward, record, torch.stack(logs).sum() if logs else None, torch.stack(entropies).mean() if entropies else None


class RealBackend:
    name = "qwen_cuda"
    device = "cuda"

    def __init__(self, gate):
        import os
        if os.environ.get("R1_MODEL_DIR"):
            raise RuntimeError("Local model override needs T1 snapshot verification; unset R1_MODEL_DIR")
        from .protocol import read_json
        gate_data = read_json(gate)
        # A bare historical engineering pass is insufficient: require current provenance.
        from r1_common import load, metadata, sha, ROOT, runtime_device, runtime_precision
        self.device = runtime_device()
        self.name = "qwen_" + self.device
        checks = ["pass", "position_and_mask_pass", "pre_drop_post_append_pass",
                  "decode_cap_pass", "irreversible_recovery_pass"]
        if not all(gate_data.get(k) is True for k in checks):
            raise RuntimeError("T1 gate lacks current end-to-end correctness attestations")
        expected = {"model_revision": MODEL_REVISION,
                    "device": self.device,
                    "precision": runtime_precision(),
                    "runtime_sha256": sha(ROOT / "scripts/r1_feasibility.py"),
                    "common_sha256": sha(ROOT / "scripts/r1_common.py"),
                    "eviction_sha256": sha(ROOT / "scripts/t2/eviction.py"),
                    "protocol_sha256": sha(ROOT / "scripts/t2/protocol.py")}
        if any(gate_data.get(k) != v for k, v in expected.items()):
            raise RuntimeError("Stale/mismatched T1 gate provenance")
        self.model, self.tokenizer = load()
        self.identity = {"backend": self.name, **metadata(runtime_precision()), "gate": gate_data,
                         "quality_metric": "synthetic_four_digit_EM"}

    def run(self, task, schedule, policy, train, generator, history_features, method="policy"):
        from r1_feasibility import episode
        from r1_common import synchronize
        from .protocol import chunk_plan
        synchronize()
        started = time.perf_counter()
        reward, record, logp, entropy = episode(
            self.model, self.tokenizer, task["task_seed"], method, policy,
            train=train, strict_shock=True, task=task, schedule_id=schedule,
            action_generator=generator, history_features=history_features)
        synchronize()
        record.update(reward=reward, backend=self.name,
                      seconds=time.perf_counter() - started,
                      task_hash=digest(task),
                      schedule_stats=schedule_stats(chunk_plan(record["context_tokens"], schedule)))
        return reward, record, logp, entropy
