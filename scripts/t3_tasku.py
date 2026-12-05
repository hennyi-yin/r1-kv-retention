"""T3 data and evaluation hand-off for the v3 Task U control (T2's 32-record generator, ``t2v3.task_adapter.uniform``).

v3 uses T2's Task U generator, not the T3 M2 ``syn-v1`` generator (same case IDs, different content and prompt
version). T2 trains Task U from ``make_case(tok, "synthetic_code", ...)``; this script publishes exactly those
cases and freezes the final split the same way as Task P. Subcommands:

  build              Train/validation sets and manifests (artifacts/t3_tasku/data); every case must equal T2's
                     make_case output and pass T2's validate_reward_pair.
  fit-prior          position_prior for Task U from the train labels (question distribution: stratum uniform,
                     then uniform over the records of that stratum).
  calibrate          Real Qwen BF16 run on the validation cases: full-cache gate (EM >= 0.90) plus the
                     non-learned baselines on the five test schedules. Validation only.
  freeze             After a passing calibration and with committed sources: generate the final split once into
                     data/t3_final (ignored by Git); record only its manifest and the isolation checks.
  materialize-final  Rebuild data/t3_final from the freeze record and verify it hash for hash.
  matrix             Export the Task U final job matrix.

Settings live in artifacts/t3_tasku/decisions.json, so the Task P decisions (hashed by T2's training provenance)
never change. This file is outside the source sets hashed by the T1/T2 gates.
"""
import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from t3.common import (MODEL_REVISION, ROOT, dump_json, git_state, load_json, load_tokenizer, obj_hash,  # noqa: E402
                       read_jsonl, sha256_file, tokenizer_identity, write_jsonl)
from t3.data import in_protected_tail, manifest  # noqa: E402
from t2v2.contract import SPLIT_START  # noqa: E402
from t2v3.task_adapter import make_case, uniform, validate_reward_pair  # noqa: E402
from t2v3.tasks import DIGIT_IDS, score  # noqa: E402

TASK_ID = "synthetic_code"
ART = ROOT / "artifacts" / "t3_tasku"
FINAL_DIR = ROOT / "data" / "t3_final"
DECISIONS = ART / "decisions.json"
PRIOR = ART / "position_prior.json"
CALIBRATION = ART / "evidence" / "calibration.json"
STRATA = {"first": range(0, 11), "middle": range(11, 21), "last": range(21, 32)}  # t2v2.tasks.synthetic
BASELINES = ["sink_recent", "k_norm", "random", "position_prior"]


def sources():
    files = ["scripts/t3_tasku.py", "scripts/t2v3/task_adapter.py", "scripts/t2v2/tasks.py", "scripts/t2v2/contract.py",
             "scripts/t3/data.py", "scripts/t3/common.py", "scripts/t3/baselines.py", "scripts/t3/runtime.py",
             "scripts/t2/eviction.py"]
    return {f: sha256_file(ROOT / f) for f in files}


def question_weights(label):
    """P(asked) for each of the 32 records in order: stratum uniform, then uniform within the stratum."""
    return [1 / (3 * len(rng)) for name, rng in STRATA.items() for _ in rng]


def check_pair(case, label, tok, allow_final=False):
    """Replay from the seed through T2's own adapter, plus tokenizer-free span checks."""
    split = case["split"]
    if split == "final" and not allow_final:
        raise ValueError("Final split is closed")
    seed = label.get("generator_seed")
    if type(seed) is not int or not 0 <= seed - SPLIT_START[split] < 1000 or case["case_id"] != f"syn-v1-{seed}":
        raise ValueError("Case ID, seed and split disagree")
    if uniform(tok, split, seed - SPLIT_START[split]) != (case, label):
        raise ValueError("Task U pair does not replay from T2's generator")
    spans = label["askable_spans"]
    if len(spans) != 32 or any(b - a != 4 or any(i not in DIGIT_IDS for i in case["prefix_ids"][a:b]) for a, b in spans):
        raise ValueError("Askable spans must be the 32 four-digit record codes")
    a, b = label["evidence_token_span"]
    if "".join(str(DIGIT_IDS.index(i)) for i in case["prefix_ids"][a:b]) != label["gold_aliases"][0]:
        raise ValueError("Gold code is not the digits at the evidence span")
    if label["evidence_token_span"] != spans[label["target_record_index"]]:
        raise ValueError("Evidence span is not the asked record's code")
    if split != "final":
        validate_reward_pair(case, label)  # exactly what T2's trainer accepts
    return case, label


def generate(tok, split, count, d):
    pairs = [uniform(tok, split, i) for i in range(count)]
    for c, l in pairs:
        if c["prompt_version"] != d["prompt_version"] or c["task_id"] != TASK_ID:
            raise SystemExit("Generated prompt version or task differs from the declared one")
        check_pair(c, l, tok, allow_final=split == "final")
    hashes = [l["context_hash"] for _, l in pairs]
    if len(set(hashes)) != len(hashes):
        raise SystemExit(f"Duplicate Task U context in {split}")
    return [c for c, _ in pairs], [l for _, l in pairs]


def set_dir(split, pv):
    return ART / "data" / split / pv


def strata(labels):
    return {"position_stratum": dict(sorted(Counter(l["position_stratum"] for l in labels).items())),
            "evidence_in_protected_tail": sum(in_protected_tail(l["evidence_token_span"]) for l in labels)}


def cmd_build(args):
    d = load_json(args.decisions)
    tok = load_tokenizer()
    out = {}
    for split, count in [("train", d["train_cases"]), ("validation", d["validation_cases"])]:
        cases, labels = generate(tok, split, count, d)
        if any(make_case(tok, TASK_ID, split, i) != (c, l) for i, (c, l) in enumerate(zip(cases, labels))):
            raise SystemExit(f"T2 make_case disagrees with the published {split} set")
        folder = set_dir(split, d["prompt_version"])
        write_jsonl(folder / "inputs.jsonl.gz", cases)
        write_jsonl(folder / "labels.jsonl.gz", labels)
        man = manifest(cases, labels, f"{split}-{d['prompt_version']}",
                       {"split": split, "strata": strata(labels), "tokenizer": tokenizer_identity(tok), "sources": sources()})
        dump_json(folder / "manifest.json", man)
        out[split] = {k: man[k] for k in ("cases", "inputs_hash", "labels_hash", "strata")}
    train = set(load_json(set_dir("train", d["prompt_version"]) / "manifest.json")["context_hashes"].values())
    val = set(load_json(set_dir("validation", d["prompt_version"]) / "manifest.json")["context_hashes"].values())
    if train & val:
        raise SystemExit("Train and validation share a context")
    print(json.dumps(out, indent=1))


def cmd_fit_prior(args):
    from t3.baselines import fit_position_prior
    d = load_json(args.decisions)
    folder = set_dir("train", d["prompt_version"])
    labels = [{**l, "askable_weights": question_weights(l)} for l in read_jsonl(folder / "labels.jsonl.gz")]
    prior = fit_position_prior(labels)
    prior |= {"task_id": TASK_ID, "train_labels_hash": load_json(folder / "manifest.json")["labels_hash"],
              "question_weights": "stratum uniform over first/middle/last record thirds, then uniform within (t2v2.tasks.synthetic)"}
    dump_json(args.output, prior)
    nonzero = [b for b, x in enumerate(prior["scores"]) if x > 0]
    print(json.dumps({"scores_hash": prior["scores_hash"], "nonzero_blocks": [min(nonzero), max(nonzero)],
                      "mass": round(sum(prior["scores"]), 6)}))


def cmd_calibrate(args):
    import torch
    from t3.baselines import block_scores
    from t3.common import load_model
    from t3.runtime import run_episode
    from t3.schedules import TEST_SCHEDULES
    d = load_json(args.decisions)
    pv = d["prompt_version"]
    prior = load_json(args.prior)
    if prior["train_labels_hash"] != load_json(set_dir("train", pv) / "manifest.json")["labels_hash"]:
        raise SystemExit("Position prior was fitted on different train labels")
    cases = read_jsonl(set_dir("validation", pv) / "inputs.jsonl.gz")
    labels = {l["case_id"]: l for l in read_jsonl(set_dir("validation", pv) / "labels.jsonl.gz")}
    tok = load_tokenizer()
    model = load_model(precision="bf16")
    dtype = str(next(model.parameters()).dtype).removeprefix("torch.")
    rows = []
    jobs = [("full_cache", None)] + [(m, s) for s in TEST_SCHEDULES for m in BASELINES]
    for case in cases:
        label = labels[case["case_id"]]
        check_pair(case, label, tok)
        for method, schedule in jobs:
            with torch.no_grad():
                row = run_episode(model, tok, case, schedule or "unconstrained", method,
                                  block_scores=block_scores(method, label, prior))
            kept = set(row["prefix_kept_positions"])
            a, b = label["evidence_token_span"]
            rows.append({"case_id": case["case_id"], "method": method, "schedule": schedule,
                         "position_stratum": label["position_stratum"], "prediction": row["prediction_raw"],
                         "em": score(row["prediction_raw"], label["gold_aliases"], TASK_ID),
                         "evidence_kept": all(p in kept for p in range(a, b)),
                         "nominal_prefix_budget": row["nominal_prefix_budget"],
                         "resident_tokens_at_query": row["resident_tokens_at_query"]})
            print(json.dumps(rows[-1]), flush=True)
    cells = defaultdict(list)
    for r in rows:
        cells[(r["method"], r["schedule"])].append(r)
    full = [r for r in rows if r["method"] == "full_cache"]
    full_em = sum(r["em"] for r in full) / len(full)
    constrained = [r for r in rows if r["method"] != "full_cache"]
    summary = {"full_cache_em": full_em, "full_cache_gate": d["full_cache_gate"], "pass": full_em >= d["full_cache_gate"],
               "full_cache_em_by_stratum": {k: sum(r["em"] for r in full if r["position_stratum"] == k) /
                                            max(1, sum(r["position_stratum"] == k for r in full)) for k in STRATA},
               "em_by_method_schedule": {f"{m}|{s}": sum(r["em"] for r in v) / len(v)
                                         for (m, s), v in sorted(cells.items(), key=lambda kv: (kv[0][0], kv[0][1] or ""))},
               "rows_em_equals_evidence_kept": [sum(r["em"] == float(r["evidence_kept"]) for r in constrained), len(constrained)]}
    record = {"schema": "t3-tasku-calibration-v1", "task_id": TASK_ID, "split": "validation", "prompt_version": pv,
              "cases": len(cases), "precision": "bf16", "model_dtype": dtype, "device": torch.cuda.get_device_name(),
              "model_revision": MODEL_REVISION, "runtime": "t3.runtime.run_episode, question in one forward pass",
              "position_prior": {k: prior[k] for k in ("version", "scores_hash", "train_labels_hash")},
              "note": "Validation only; final cases are never read.", "summary": summary,
              "git": git_state(), "sources": sources(), "rows": rows}
    dump_json(args.output, record)
    print(json.dumps(summary, indent=1))
    if not summary["pass"] or dtype != "bfloat16":
        raise SystemExit("Task U calibration failed")


def other_hashes():
    """Context hashes of every non-final set and of every frozen final manifest elsewhere."""
    found = set()
    for base in [ART / "data", ROOT / "artifacts" / "t3_taskp" / "data", ROOT / "artifacts" / "t3_m2" / "data"]:
        for p in base.glob("*/*/labels.jsonl.gz"):
            found |= {l["context_hash"] for l in read_jsonl(p)}
    for p in list((ROOT / "artifacts" / "t3_m2" / "final_manifest").glob("*.json")) + \
            [ROOT / "artifacts" / "t3_taskp" / "final_manifest.json"]:
        if p.exists():
            found |= set(load_json(p)["context_hashes"].values())
    return found


def build_final(d, tok):
    cases, labels = generate(tok, "final", d["final_cases"], d)
    hashes = {l["context_hash"] for l in labels}
    isolation = {"final_vs_other_sets_hash_overlap": len(hashes & other_hashes()),
                 "final_hashes_unique": len(hashes) == len(labels)}
    if isolation["final_vs_other_sets_hash_overlap"] or not isolation["final_hashes_unique"]:
        raise SystemExit(f"Isolation failed: {isolation}")
    return cases, labels, isolation


def cmd_freeze(args):
    d = load_json(args.decisions)
    out = Path(args.output)
    if (out / "freeze.json").exists():
        raise SystemExit("A Task U freeze already exists; never regenerate the final split")
    cal = load_json(args.calibration)
    if not cal["summary"]["pass"] or cal["prompt_version"] != d["prompt_version"] or cal["precision"] != "bf16":
        raise SystemExit("A passing BF16 Task U calibration for the declared prompt version is required")
    current = sources()
    for f in ("scripts/t2v2/tasks.py", "scripts/t2v3/task_adapter.py"):
        if cal["sources"][f] != current[f]:
            raise SystemExit(f"{f} changed after calibration; recalibrate first")
    prior = load_json(ROOT / d["position_prior_file"])
    if prior["train_labels_hash"] != load_json(set_dir("train", d["prompt_version"]) / "manifest.json")["labels_hash"] \
            or obj_hash(prior["scores"]) != prior["scores_hash"]:
        raise SystemExit("The Task U position prior must match the committed train labels")
    git = git_state()
    if git.get("dirty_tracked_sources") and not args.allow_dirty:
        raise SystemExit("Commit the sources before freezing")
    tok = load_tokenizer()
    cases, labels, isolation = build_final(d, tok)
    folder = Path(args.final_dir) / d["prompt_version"]
    write_jsonl(folder / "inputs.jsonl.gz", cases)
    write_jsonl(folder / "labels.jsonl.gz", labels)
    man = manifest(cases, labels, f"final-{d['prompt_version']}", {"local_path": f"data/t3_final/{d['prompt_version']}"})
    dump_json(out / "final_manifest.json", man)
    record = {"freeze_id": "t3-tasku-freeze-v1", "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "decisions": d,
              "model_revision": MODEL_REVISION, "tokenizer": tokenizer_identity(tok),
              "calibration_sha256": sha256_file(args.calibration),
              "position_prior": {k: prior[k] for k in ("version", "scores_hash", "train_labels_hash")},
              "final_manifest": {k: man[k] for k in ("manifest_id", "inputs_hash", "labels_hash", "cases")},
              "final_strata": strata(labels), "isolation": isolation, "git": git, "sources": current,
              "final_results_viewed": False}
    dump_json(out / "freeze.json", record)
    print(json.dumps({k: record[k] for k in ("final_manifest", "final_strata", "isolation")}, indent=1))


def cmd_materialize(args):
    fr = load_json(args.freeze)
    tok = load_tokenizer()
    if tokenizer_identity(tok) != fr["tokenizer"]:
        raise SystemExit("Tokenizer differs from the frozen one")
    cases, labels, _ = build_final(fr["decisions"], tok)
    man = manifest(cases, labels, f"final-{fr['decisions']['prompt_version']}")
    local = load_json(Path(args.freeze).parent / "final_manifest.json")
    checks = {"inputs": man["inputs_hash"] == fr["final_manifest"]["inputs_hash"] == local["inputs_hash"],
              "labels": man["labels_hash"] == fr["final_manifest"]["labels_hash"] == local["labels_hash"],
              "case_ids": man["case_ids"] == local["case_ids"], "context_hashes": man["context_hashes"] == local["context_hashes"]}
    if not all(checks.values()):
        raise SystemExit(f"Rebuild does not reproduce the frozen Task U final split: {checks}")
    folder = Path(args.final_dir) / fr["decisions"]["prompt_version"]
    write_jsonl(folder / "inputs.jsonl.gz", cases)
    write_jsonl(folder / "labels.jsonl.gz", labels)
    print(json.dumps({"freeze_id": fr["freeze_id"], "verified": checks}, indent=1))


def cmd_matrix(args):
    from t3_taskp import matrix_jobs
    fr = load_json(args.freeze)
    d = fr["decisions"]
    jobs = matrix_jobs(d, load_json(Path(args.freeze).parent / "final_manifest.json")["case_ids"])
    out = {"freeze_id": fr["freeze_id"], "task_id": TASK_ID, "split": "final", "jobs": len(jobs),
           "inputs": f"data/t3_final/{d['prompt_version']}/inputs.jsonl.gz",
           "jobs_by_method": dict(sorted(Counter(j["method_id"] for j in jobs).items())),
           "join_key": ["case_id", "prompt_version", "method_id", "schedule_id", "checkpoint_id"],
           "rules": ["Run every job in CUDA BF16 at the pinned model revision; retry infrastructure failures, never drop jobs.",
                     "Rebuild the inputs with `scripts/t3_tasku.py materialize-final` first; it refuses any hash difference.",
                     "Case IDs repeat the T3 M2 syn-v1 IDs with different content; always join on prompt_version too.",
                     "position_prior uses the frozen Task U prior (hash in the freeze record).",
                     "Checkpoint slots map, in index order, to the passing T2 v3 handoff index of the named stage.",
                     "Score with the strict four-digit scorer; labels are joined only after every job has run."],
           "matrix_hash": obj_hash(jobs)}
    dump_json(args.output, out)
    write_jsonl(Path(args.output).with_suffix(".jobs.jsonl.gz"), jobs)
    print(json.dumps({k: v for k, v in out.items() if k != "rules"}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ["build", "fit-prior", "calibrate", "freeze"]:
        p = sub.add_parser(name)
        p.add_argument("--decisions", default=str(DECISIONS))
    sub.choices["fit-prior"].add_argument("--output", default=str(PRIOR))
    sub.choices["calibrate"].add_argument("--prior", default=str(PRIOR))
    sub.choices["calibrate"].add_argument("--output", default=str(CALIBRATION))
    f = sub.choices["freeze"]
    f.add_argument("--calibration", default=str(CALIBRATION))
    f.add_argument("--output", default=str(ART))
    f.add_argument("--final-dir", default=str(FINAL_DIR))
    f.add_argument("--allow-dirty", action="store_true", help="Dry runs only; a real freeze needs committed sources")
    m = sub.add_parser("materialize-final")
    m.add_argument("--freeze", default=str(ART / "freeze.json"))
    m.add_argument("--final-dir", default=str(FINAL_DIR))
    x = sub.add_parser("matrix")
    x.add_argument("--freeze", default=str(ART / "freeze.json"))
    x.add_argument("--output", default=str(ART / "tasku_job_matrix.json"))
    args = ap.parse_args()
    {"build": cmd_build, "fit-prior": cmd_fit_prior, "calibrate": cmd_calibrate, "freeze": cmd_freeze,
     "materialize-final": cmd_materialize, "matrix": cmd_matrix}[args.cmd](args)


if __name__ == "__main__":
    main()
