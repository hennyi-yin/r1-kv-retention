"""Read-only interoperability smoke against the newly published T2 branch.

Tests policy-object inference on the SAME bridge inputs. Does not convert
checkpoint schemas or claim equivalence of the two training/data protocols.
"""
from dataclasses import asdict
import io
from pathlib import Path
import subprocess
import sys
import zipfile

import torch
from r1_common import ROOT, dump, load, sha
from r1_feasibility import forward
from t2_policy import load_policy
from t2_runtime import make_case, run_episode, strict_code_reward

REMOTE_COMMIT = "02b0f0d6e5f81d6b2bbbc0760bed91e98c7f5c17"


def main():
    target = ROOT/"results/t2_remote_interop"
    target.mkdir(parents=True, exist_ok=True)
    archive = subprocess.check_output(["git", "archive", "--format=zip", REMOTE_COMMIT,
                                       "scripts/t2", "scripts/t2v2"], cwd=ROOT)
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        for name in bundle.namelist():
            if not (target/name).resolve().is_relative_to(target.resolve()):
                raise RuntimeError("Unsafe archive path")
        bundle.extractall(target)
    sys.path.insert(0, str(target/"scripts"))
    from t2.policy import Retainer
    from t2v2.runtime import run as remote_run
    index = __import__("json").loads((ROOT/"artifacts/t2_v1/checkpoint_index.json").read_text())
    probe_checks = []
    for entry in index["checkpoints"]:
        own, _ = load_policy(ROOT/"artifacts/t2_v1"/entry["checkpoint"])
        other = Retainer()
        other.net.load_state_dict(own.net.state_dict(), strict=True)
        probe = torch.linspace(-1, 1, 90).reshape(10, 9)
        with torch.no_grad():
            equal = torch.equal(own(probe), other(probe*own.feature_mask))
        probe_checks.append({"policy_id": entry["policy_id"], "feature_probe_logits_exact": equal})
    model, tok = load()
    records = []
    for name in ["shock_seed7917", "shock_nodelta_seed7917"]:
        path = ROOT/f"artifacts/t2_v1/checkpoints/{name}.pt"
        policy, _ = load_policy(path, "cuda")
        for seed in [52000, 52002]:
            case, label = make_case(tok, seed, "validation")
            for schedule in ["early_drop", "late_drop"]:
                own, _, _ = run_episode(model, case, schedule, policy)
                remote, _, _ = remote_run(model, tok, asdict(case), schedule, "rl", policy,
                                          forward_fn=forward, synchronized_timing=True)
                own_text = tok.decode(own["generated_token_ids"], skip_special_tokens=True)
                record = {"policy_id": name, "checkpoint_sha256": sha(path),
                    "case_id": case.case_id, "schedule_id": schedule,
                    "retained_prefix_equal": own["prefix_positions"] == remote["prefix_kept_positions"],
                    "prediction_equal": own_text == remote["prediction_raw"],
                    "bridge_prediction": own_text, "remote_prediction": remote["prediction_raw"],
                    "bridge_correct": bool(strict_code_reward(own_text, label["gold_aliases"])),
                    "remote_correct": bool(strict_code_reward(remote["prediction_raw"], label["gold_aliases"])),
                    "remote_query_policy_calls": remote["query_policy_calls"],
                    "remote_query_evictions": remote["query_evictions"]}
                records.append(record)
    result = {"remote_commit": REMOTE_COMMIT, "feature_probes": probe_checks,
              "paired_episodes": records, "unique_cases": 2,
              "scope": "Inference API on same T2 bridge inputs and BF16 model only; not a dataset/precision/training equivalence test",
              "pass": all(r["feature_probe_logits_exact"] for r in probe_checks) and
                      all(r["retained_prefix_equal"] and r["prediction_equal"] and
                          r["remote_query_policy_calls"] == r["remote_query_evictions"] == 0 for r in records)}
    dump(ROOT/"artifacts/t2_v1/diagnostics/remote_t2_interop.json", result)
    print(__import__("json").dumps({"pass": result["pass"], "feature_probes": len(probe_checks),
                                  "paired_episodes": len(records), "unique_cases": 2}))


if __name__ == "__main__":
    main()
