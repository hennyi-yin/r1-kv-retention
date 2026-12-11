"""Development-only representation probe. No question, policy training or final split.

extract: verified Qwen BF16 prefix KV -> original 25D features on a common full-prefix
reference state. fit: frozen linear probes, context-disjoint train/development,
paired context bootstrap. This is not CUDA validation or evidence of policy gains.
"""
import argparse
import hashlib
import io
import json
import sys
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from t3.common import load_json, read_jsonl, obj_hash

TRAIN = ROOT / "artifacts/t3_taskp/data/train/synp-v3-qwen3-nonthinking-code-cue"
DEV = ROOT / "artifacts/t3_supp/data/development"
ART = ROOT / "artifacts/t2_supp_20261210"
SEED = 20261210
GROUPS = {"structure": [0, 3, 4, 5, 6, 7, 8], "legacy_rms_structure": list(range(9)),
          "projection_only": list(range(9, 25)), "full": list(range(25)),
          "projection_permuted": list(range(25)), "train_labels_permuted": list(range(25))}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""): h.update(block)
    return h.hexdigest()


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def datasets():
    out = {}
    for name, folder, count in [("train", TRAIN, 256), ("development", DEV, 96)]:
        cases, labels = read_jsonl(folder / "inputs.jsonl.gz"), read_jsonl(folder / "labels.jsonl.gz")
        man = load_json(folder / "manifest.json")
        if len(cases) != count or obj_hash(cases) != man["inputs_hash"] or obj_hash(labels) != man["labels_hash"]:
            raise ValueError("Dataset manifest mismatch")
        by = {x["case_id"]: x for x in labels}
        if len(by) != count or any(c["case_id"] not in by or c["split"] not in ["train", "validation"] for c in cases):
            raise ValueError("Only unique training/development cases allowed")
        out[name] = (cases, by)
    a, b = ({v["context_hash"] for v in out[k][1].values()} for k in ["train", "development"])
    if a & b: raise ValueError("Train/development context leakage")
    return out


def archived_projection():
    import torch
    index = load_json(ROOT / "artifacts/t1_delivery_20261209/indexes/main_index.json")
    row = next(c for c in index["checkpoints"] if c["run_id"] == "v3-main-shock-s7917")
    name = "checkpoints/" + row["run_id"] + "/initial.pt"
    with zipfile.ZipFile(ROOT / "artifacts/t1_delivery_20261209/checkpoints.zip") as z: data = z.read(name)
    if hashlib.sha256(data).hexdigest() != row["initial_checkpoint_sha256"]:
        raise ValueError("Archived checkpoint hash differs")
    projection = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)["policy"]["content_projection"]
    return projection, hashlib.sha256(projection.numpy().tobytes()).hexdigest()


def extract_case(model, prefix_ids, projection, device):
    """Feature function never receives query IDs, a label, status or gold answer."""
    import torch
    from t2.block_ops import block_layout
    from t2v3.features import raw_features, normalize_candidates
    ids = torch.tensor([prefix_ids], device=device)
    # The Qwen trunk is identical to the LM's trunk; the unused vocabulary head
    # is omitted because the probe never predicts/generates a question answer.
    with torch.no_grad():
        result = model.model(input_ids=ids, position_ids=torch.arange(len(prefix_ids), device=device)[None],
                             use_cache=True, return_dict=True)
    cache = result.past_key_values
    layers = [None] * len(cache.layers)
    for i in [14, len(layers) - 1]:
        layers[i] = SimpleNamespace(keys=cache.layers[i].keys.detach().cpu(), values=cache.layers[i].values.detach().cpu())
    positions = torch.arange(len(prefix_ids), dtype=torch.long)
    layout = block_layout(positions)
    raw = raw_features(SimpleNamespace(layers=layers), positions, 448, 0, projection, 14, layout)
    eligible = layout.eligible
    x = normalize_candidates(raw[eligible]).numpy()
    blocks = layout.ids[eligible].numpy()
    del result, cache, layers
    return x, blocks


def extract(model_dir, device, output):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM
    from t1_native import assets
    from t2.backends import parameter_hash
    expected = load_json(ROOT / "artifacts/t2_v31_freeze_20261206/training_freeze.json")["pilot_index"]["checkpoints"][0]["backend"]["verified_model_assets"]
    if assets(str(model_dir)) != expected: raise ValueError("Model assets differ from audited training assets")
    if device == "mps" and not torch.backends.mps.is_available(): raise ValueError("MPS unavailable")
    torch.set_num_threads(6)
    data = datasets(); projection, projection_sha = archived_projection()
    model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True, torch_dtype=torch.bfloat16,
                                                attn_implementation="sdpa").to(device).eval().requires_grad_(False)
    before = parameter_hash(model)
    x, y, groups, block_ids, parts = [], [], [], [], []
    started = time.perf_counter()
    for part, (cases, labels) in data.items():
        for case in cases:
            values, blocks = extract_case(model, case["prefix_ids"], projection, device)
            label = labels[case["case_id"]]
            # Header is trivial and not a retrieval record. Protected blocks are
            # already excluded by the original block_layout above.
            keep = [i for i, b in enumerate(blocks) if label["block_kinds"][int(b)] != "header"]
            x.extend(values[keep]); y.extend(int(label["block_kinds"][int(blocks[i])] == "active") for i in keep)
            block_ids.extend(int(blocks[i]) for i in keep)
            groups.extend([case["case_id"]] * len(keep)); parts.extend([part] * len(keep))
            if len(set(groups)) % 16 == 0:
                print(json.dumps({"contexts": len(set(groups)), "seconds": round(time.perf_counter() - started, 2)}), flush=True)
    if device == "mps": torch.mps.synchronize()
    if before != parameter_hash(model) or any(p.grad is not None or p.requires_grad for p in model.parameters()):
        raise ValueError("Frozen model changed")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, features=np.asarray(x, dtype=np.float32), labels=np.asarray(y),
                        context=np.asarray(groups), block=np.asarray(block_ids), split=np.asarray(parts))
    receipt = {"scope": "representation information, common unpruned prefix state; not online policy efficacy",
               "model_revision": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e", "model_assets_match_training": True,
               "device": device, "precision": "bf16", "torch": torch.__version__, "transformers": transformers.__version__,
               "feature_reductions": "original FP32 feature functions on CPU, archived fixed projection",
               "cache_state": "full 1024-token prefix, causal trunk, capacity feature 448, delta 0",
               "prefix_only": True, "query_tokens_fed": 0, "final_cases_accessed": False,
               "contexts": {k: len(v[0]) for k, v in data.items()}, "block_rows": len(y),
               "model_parameter_hash": before, "model_weights_unchanged": True, "projection_sha256": projection_sha,
               "features_sha256": sha(output), "seconds": time.perf_counter() - started,
               "extractor_driver_sha256": sha(Path(__file__)),
               "bound_feature_sources_sha256": {f: sha(ROOT / f) for f in
                   ["scripts/t2v3/features.py", "scripts/t2/block_ops.py", "scripts/t2v3/tasks.py"]},
               "inputs_sha256": {str(p.relative_to(ROOT)): sha(p) for f in [TRAIN, DEV] for p in
                                 [f / "inputs.jsonl.gz", f / "labels.jsonl.gz", f / "manifest.json"]}}
    dump(output.with_suffix(".receipt.json"), receipt)
    print(json.dumps(receipt, indent=2), flush=True)


def permute_context(array, groups, rng):
    out = array.copy()
    for c in np.unique(groups):
        ids = np.flatnonzero(groups == c); out[ids] = array[rng.permutation(ids)]
    return out


def fit(features, output):
    import sklearn
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score, balanced_accuracy_score, log_loss
    d = np.load(features, allow_pickle=False)
    x, y, groups, split = (d[k] for k in ["features", "labels", "context", "split"])
    train, dev = split == "train", split == "development"
    if set(groups[train]) & set(groups[dev]) or set(split) != {"train", "development"}:
        raise ValueError("Context split contamination")
    if not np.isfinite(x).all() or set(np.unique(y)) != {0, 1}: raise ValueError("Invalid features or targets")
    scores, models = {}, {}
    contexts = sorted(set(groups[dev]))
    context_scores = []
    for name, columns in GROUPS.items():
        xx, yy = x.copy(), y.copy()
        rng = np.random.default_rng(SEED)
        if name == "projection_permuted": xx[:, 9:] = permute_context(xx[:, 9:], groups, rng)
        if name == "train_labels_permuted": yy[train] = permute_context(yy[train], groups[train], rng)
        scaler = StandardScaler().fit(xx[train][:, columns])
        clf = LogisticRegression(C=1., solver="lbfgs", max_iter=2000, class_weight="balanced", random_state=SEED)
        clf.fit(scaler.transform(xx[train][:, columns]), yy[train])
        if clf.n_iter_[0] >= 2000: raise ValueError("Probe did not converge")
        prob = clf.predict_proba(scaler.transform(xx[dev][:, columns]))[:, 1]
        metrics = []
        for c in contexts:
            ids = groups[dev] == c; yc, pc = y[dev][ids], prob[ids]
            if len(set(yc)) != 2: raise ValueError("No two-class held-out context")
            metrics.append({"context": c, "probe": name, "auc": roc_auc_score(yc, pc),
                            "balanced_accuracy": balanced_accuracy_score(yc, pc >= .5),
                            "log_loss": log_loss(yc, pc, labels=[0, 1])})
        context_scores.extend(metrics)
        scores[name] = {k: float(np.mean([r[k] for r in metrics])) for k in ["auc", "balanced_accuracy", "log_loss"]}
        models[name] = {"columns": columns, "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist(),
                        "coef": clf.coef_.tolist(), "intercept": clf.intercept_.tolist(), "iterations": int(clf.n_iter_[0])}
    # A single train-only label shuffle can accidentally rank the true held-out
    # labels despite near-constant probabilities. Preserve it above, but never
    # interpret its AUC as a calibrated null. For a GLOBAL label-null diagnostic, shuffle
    # both train and held-out labels independently within context, refit BOTH
    # nested probes, and retain every replicate rather than selecting a seed.
    # This destroys the baseline RMS/structure signal too: it is NOT a
    # conditional test of additional projection information given that baseline.
    null_rng = np.random.default_rng(SEED + 2)
    null = []
    transformed = {}
    for name in ["legacy_rms_structure", "full"]:
        columns = GROUPS[name]
        scaler = StandardScaler().fit(x[train][:, columns])
        transformed[name] = (scaler.transform(x[train][:, columns]), scaler.transform(x[dev][:, columns]))
    for iteration in range(199):
        yt = permute_context(y[train], groups[train], null_rng)
        yd = permute_context(y[dev], groups[dev], null_rng)
        auc = {}
        for name, (xt, xd) in transformed.items():
            clf = LogisticRegression(C=1., solver="lbfgs", max_iter=2000, class_weight="balanced", random_state=SEED)
            clf.fit(xt, yt)
            if clf.n_iter_[0] >= 2000: raise ValueError("Permutation probe did not converge")
            prob = clf.predict_proba(xd)[:, 1]
            auc[name] = float(np.mean([roc_auc_score(yd[groups[dev] == c], prob[groups[dev] == c]) for c in contexts]))
        null.append({"iteration": iteration, **auc, "increment": auc["full"] - auc["legacy_rms_structure"]})
    paired = {}
    rng = np.random.default_rng(SEED + 1)
    idx = rng.integers(0, len(contexts), size=(5000, len(contexts)))
    for metric in ["auc", "balanced_accuracy", "log_loss"]:
        a = np.array([r[metric] for r in context_scores if r["probe"] == "full"])
        b = np.array([r[metric] for r in context_scores if r["probe"] == "legacy_rms_structure"])
        diff = a - b
        bs = diff[idx].mean(axis=1)
        paired[metric] = {"full_minus_legacy": float(diff.mean()), "ci95_context_bootstrap": np.quantile(bs, [.025, .975]).tolist()}
    out = {"schema": "t2-supp-feature-probe-v1", "scope": "diagnostic only, not a policy accuracy test",
           "target": "ACTIVE vs other unprotected non-header blocks", "primary_metric": "mean per-context AUC",
           "training_contexts": len(set(groups[train])), "development_contexts": len(contexts),
           "feature_sha256": sha(features), "extract_receipt": load_json(features.with_suffix(".receipt.json")),
           "probe_hyperparameters": {"C": 1, "solver": "lbfgs", "class_weight": "balanced", "threshold": .5,
                                     "max_iter": 2000, "tuning": "none; scaler and probes fit on train only"},
           "sklearn": sklearn.__version__, "metrics": scores, "paired_differences": paired,
           "interpretation_limit": "Observed AUC differences and context-bootstrap intervals are descriptive, conditional on the fixed training bank and fitted probes. The global label-null diagnostic is not a conditional incremental test beyond RMS/structure. Decodability does not establish RL use or improved EM.",
           "train_only_shuffle_warning": "Single train-only shuffled-label AUC is not a calibrated null; all original results retained.",
           "permutation_null": {"repetitions": 199, "both_train_and_development_labels_shuffled_within_context": True,
                                "global_label_null_diagnostic_p_mc": (1 + sum(r["increment"] >= paired["auc"]["full_minus_legacy"] for r in null)) / 200,
                                "statistic": "full_minus_legacy_mean_context_auc",
                                "null_scope": "Both-split within-context label shuffles destroy all feature-label association, including the RMS/structure baseline relationship.",
                                "conditional_increment_test": False,
                                "full_auc_mean": float(np.mean([r["full"] for r in null])), "replicates": null},
           "models": models, "context_metrics": context_scores, "driver_sha256": sha(Path(__file__))}
    dump(output, out); print(json.dumps({"metrics": scores, "paired_differences": paired}, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest="command", required=True)
    e = sub.add_parser("extract"); e.add_argument("--model-dir", type=Path, required=True)
    e.add_argument("--device", choices=["mps", "cuda", "cpu"], default="mps"); e.add_argument("--output", type=Path, required=True)
    f = sub.add_parser("fit"); f.add_argument("--features", type=Path, required=True); f.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.command == "extract": extract(args.model_dir, args.device, args.output)
    else: fit(args.features, args.output)
