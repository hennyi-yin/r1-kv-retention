"""M2 freeze: record decisions, build the final split once, export T1's job matrix.

The final inputs and labels are written under ``data/t3_final`` (ignored by Git)
and identified in the repository only by a manifest of case IDs and hashes.
They can be regenerated deterministically and verified against that manifest.
"""

import json
import time
from pathlib import Path

from . import data
from .common import (MODEL_REVISION, ROOT, context_hash, dump_json, git_state, load_json, load_tokenizer,
                     obj_hash, read_jsonl, source_hashes, tokenizer_identity, write_jsonl)
from .schedules import TEST_SCHEDULES, check_matched_pair
from .runtime import case_random_seed

FINAL_DIR = ROOT / "data" / "t3_final"
REQUIRED = ["synthetic_prompt", "qa_prompt", "synthetic_final_cases", "qa_final_per_article",
            "schedules", "constrained_methods", "reference_methods", "decode", "evidence"]


def freeze(args):
    decisions = load_json(args.decisions)
    missing = [k for k in REQUIRED if k not in decisions]
    if missing:
        raise SystemExit(f"Decision file lacks {missing}")
    if decisions["schedules"] != TEST_SCHEDULES or "k_norm_min_diag" in decisions["constrained_methods"]:
        raise SystemExit("Final schedules must be the declared five; k_norm_min_diag is validation-only")
    tok = load_tokenizer()
    out = Path(args.output)
    sets, isolation, qa_report = build_final(decisions, tok, out)
    (syn_cases, syn_labels, _), (qa_cases, qa_labels, _) = sets["synthetic"], sets["qa"]
    manifests = {}
    for name, (cases, labels, pv) in sets.items():
        folder = FINAL_DIR / pv
        write_jsonl(folder / "inputs.jsonl.gz", cases)
        write_jsonl(folder / "labels.jsonl.gz", labels)
        man = data.manifest(cases, labels, f"final-{pv}")
        man["local_path"] = str(folder.relative_to(ROOT)).replace("\\", "/")
        manifests[name] = man
        dump_json(out / "final_manifest" / f"{pv}.json", man)
    record = {
        "freeze_id": "t3-m2-freeze-v1", "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "decisions": decisions, "model_revision": MODEL_REVISION, "tokenizer": tokenizer_identity(tok),
        "squad_sha256": data.SQUAD_SHA256, "schedules": check_matched_pair(),
        "final_counts": {"synthetic": len(syn_cases), "qa": len(qa_cases), "qa_articles": len({l["article_id"] for l in qa_labels}),
                         "qa_shortfalls": qa_report["shortfalls"]},
        "final_strata": {"synthetic": dict(sorted(__import__("collections").Counter(l["position_stratum"] for l in syn_labels).items())),
                         "qa_placement": dict(sorted(__import__("collections").Counter(l["passage_placement"] for l in qa_labels).items()))},
        "final_manifests": {k: {"manifest_id": m["manifest_id"], "inputs_hash": m["inputs_hash"],
                                "labels_hash": m["labels_hash"], "cases": m["cases"]} for k, m in manifests.items()},
        "isolation": isolation, "git": git_state(), "sources": source_hashes(),
        "final_results_viewed": False,
    }
    dump_json(out / "freeze.json", record)
    print(json.dumps({k: record[k] for k in ("final_counts", "final_strata", "isolation")}, indent=1))


def build_final(decisions, tok, out):
    """Generate the final split deterministically and check isolation; writes nothing."""
    syn_cases, syn_labels = data.synthetic_split(tok, "final", decisions["synthetic_final_cases"], decisions["synthetic_prompt"])
    articles = data.load_squad(ROOT / "data" / "raw" / data.SQUAD_FILE)
    qa_cases, qa_labels, qa_report = data.squad_split(tok, articles, "final", decisions["qa_final_per_article"],
                                                      decisions["qa_prompt"])
    cb_version = data.CLOSED_BOOK_PROMPTS[decisions["qa_prompt"]]
    cb_cases = [data.closed_book_case(tok, l, decisions["qa_prompt"]) for l in qa_labels]
    cb_labels = [{**l, "prompt_version": cb_version, "context_hash": context_hash(c["prefix_ids"]),
                  "evidence_token_span": None} for c, l in zip(cb_cases, qa_labels)]
    for c, l in list(zip(syn_cases, syn_labels)) + list(zip(qa_cases, qa_labels)):
        data.validate_pair(c, l)
    # isolation against validation, training pool and pilot
    val_hashes, train_hashes = set(), set()
    for p in (out / "data" / "validation").glob("*/labels.jsonl.gz"):
        val_hashes |= {l["context_hash"] for l in read_jsonl(p)}
    for p in (out / "data" / "train").glob("*/labels.jsonl.gz"):
        train_hashes |= {l["context_hash"] for l in read_jsonl(p)}
    pilot_hashes, pilot_records = data.historical_pilot_hashes(tok)
    final_hashes = {l["context_hash"] for l in syn_labels + qa_labels}
    val_articles = {l["article_id"] for p in (out / "data" / "validation").glob("qa-v1-*/labels.jsonl.gz")
                    for l in read_jsonl(p)}
    isolation = {"final_vs_validation_hash_overlap": len(final_hashes & val_hashes),
                 "final_vs_train_hash_overlap": len(final_hashes & train_hashes),
                 "final_vs_pilot_hash_overlap": len(final_hashes & pilot_hashes),
                 "final_vs_pilot_record_set_overlap": len({l["record_set_hash"] for l in syn_labels} & pilot_records),
                 "final_vs_validation_article_overlap": len({l["article_id"] for l in qa_labels} & val_articles),
                 "final_hashes_unique": len(final_hashes) == len(syn_labels) + len(qa_labels)}
    if any(v for k, v in isolation.items() if k.endswith("overlap")) or not isolation["final_hashes_unique"]:
        raise SystemExit(f"Isolation failed: {isolation}")
    sets = {"synthetic": (syn_cases, syn_labels, decisions["synthetic_prompt"]),
            "qa": (qa_cases, qa_labels, decisions["qa_prompt"]),
            "qa_closed_book": (cb_cases, cb_labels, cb_version)}
    return sets, isolation, qa_report


def materialize(args):
    """Rebuild the frozen final split into data/t3_final and verify it against the committed freeze record.

    For the team member who runs the final matrix: it never rewrites freeze.json or the manifests, and it
    refuses to write anything unless every set reproduces the frozen case IDs and content hashes exactly.
    """
    art = ROOT / "artifacts" / "t3_m2"
    fr = load_json(args.freeze)
    tok = load_tokenizer()
    if tokenizer_identity(tok) != fr["tokenizer"]:
        raise SystemExit("Tokenizer differs from the frozen one; use the pinned model revision")
    sets, isolation, _ = build_final(fr["decisions"], tok, art)
    checks = {}
    for name, (cases, labels, pv) in sets.items():
        man = data.manifest(cases, labels, f"final-{pv}")
        frozen, local = fr["final_manifests"][name], load_json(art / "final_manifest" / f"{pv}.json")
        checks[name] = {"prompt_version": pv, "cases": len(cases),
                        "inputs_hash_matches": man["inputs_hash"] == frozen["inputs_hash"] == local["inputs_hash"],
                        "labels_hash_matches": man["labels_hash"] == frozen["labels_hash"] == local["labels_hash"],
                        "case_ids_match": man["case_ids"] == local["case_ids"],
                        "context_hashes_match": man["context_hashes"] == local["context_hashes"]}
    ok = all(all(v for k, v in c.items() if k.endswith("match") or k.endswith("matches")) for c in checks.values())
    if not ok:
        raise SystemExit(f"Rebuild does not reproduce the frozen final split: {json.dumps(checks)}")
    for name, (cases, labels, pv) in sets.items():
        write_jsonl(FINAL_DIR / pv / "inputs.jsonl.gz", cases)
        write_jsonl(FINAL_DIR / pv / "labels.jsonl.gz", labels)
    print(json.dumps({"freeze_id": fr["freeze_id"], "verified": True, "isolation": isolation, "sets": checks}, indent=1))


def matrix_jobs(d, sets):
    """Jobs for ``sets`` = [(set_name, prompt_version, case_ids)]; RL jobs name T2 checkpoint-index slots."""
    rl = d.get("rl_checkpoints_per_setting", 3) * len(d.get("training_settings", ["fixed", "episode_random", "shock"]))
    jobs = []
    for name, pv, case_ids in sets:
        for cid in case_ids:
            if name == "qa_closed_book":
                jobs.append({"case_id": cid, "prompt_version": pv, "method_id": "closed_book", "schedule_id": None, "checkpoint": None,
                             "random_case_seed": None})
                continue
            jobs.append({"case_id": cid, "prompt_version": pv, "method_id": "full_cache", "schedule_id": None, "checkpoint": None,
                         "random_case_seed": None})
            for s in d["schedules"]:
                for m in d["constrained_methods"]:
                    if m == "rl":
                        for k in range(rl):
                            jobs.append({"case_id": cid, "prompt_version": pv, "method_id": "rl", "schedule_id": s,
                                         "checkpoint": f"<T2 checkpoint index entry {k + 1}/{rl}>", "random_case_seed": None})
                    else:
                        jobs.append({"case_id": cid, "prompt_version": pv, "method_id": m, "schedule_id": s, "checkpoint": None,
                                     "random_case_seed": case_random_seed(cid) if m == "random" else None})
    return jobs


def export_matrix(args):
    fr = load_json(args.freeze)
    d = fr["decisions"]
    art = ROOT / "artifacts" / "t3_m2"
    split = getattr(args, "split", "final")
    sets = []
    for name, man in fr["final_manifests"].items():
        pv = man["manifest_id"].removeprefix("final-")
        if split == "final":
            ids = load_json(art / "final_manifest" / f"{pv}.json")["case_ids"]
        else:  # validation smoke matrix: same layout on already-used validation cases
            ids = [c["case_id"] for c in read_jsonl(art / "data" / "validation" / pv / "inputs.jsonl.gz")]
            ids = ids[:args.cases_per_set] if args.cases_per_set else ids
        sets.append((name, pv, ids))
    jobs = matrix_jobs(d, sets)
    by = __import__("collections").Counter((j["prompt_version"], j["method_id"]) for j in jobs)
    est = d.get("runtime_seconds_per_episode", {})
    seconds = sum(n * est.get(f"{pv.split('-')[0]}|{m}", est.get(pv.split("-")[0], 0)) for (pv, m), n in by.items())
    inputs = {pv: (f"data/t3_final/{pv}/inputs.jsonl.gz" if split == "final" else f"artifacts/t3_m2/data/validation/{pv}/inputs.jsonl.gz")
              for _, pv, _ in sets}
    out = {"freeze_id": fr["freeze_id"], "split": split, "jobs": len(jobs),
           "inputs": inputs,
           "jobs_by_prompt_and_method": {f"{pv}|{m}": n for (pv, m), n in sorted(by.items())},
           "estimated_gpu_hours_on_reference_gpu": round(seconds / 3600, 2), "runtime_basis": est,
           "join_key": ["case_id", "prompt_version", "method_id", "schedule_id", "checkpoint_id"],
           "rules": ["Run every job; infrastructure failures are retried, never dropped.",
                     "Run the matrix with `scripts/t3_run.py run-matrix` (T3 runtime). It resolves the RL slots to the nine "
                     "main entries of T2's checkpoint index, verifies inputs, checkpoints and seeds, resumes, and writes rows "
                     "that `score` and `check` accept. Rows from another runtime are not accepted by the T3 audit.",
                     "RL slot k is the k-th entry with role 'main' in the checkpoint index, in index order; rows carry "
                     "checkpoint_id, training_setting, policy_seed and checkpoint_sha256 from that entry.",
                     "Feed the question in one forward pass (T3 runtime default). The T1 runtime's 32-token query pieces "
                     "flipped 5/160 validation predictions through BF16 rounding (artifacts/t3_m2/evidence/interop_t1_runtime.json).",
                     "Random-baseline jobs carry random_case_seed (T3 convention, t3.runtime.case_random_seed); the block sampler "
                     "uses exactly that value, not 814 + sha256(case_id)[:8], and the row records it.",
                     "Score with `scripts/t3_run.py score`; audit with `scripts/t3_run.py check --matrix ... --checkpoint-index ...` "
                     "before aggregation."],
           "matrix_hash": obj_hash(jobs)}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    dump_json(args.output, out)
    write_jsonl(Path(args.output).with_suffix(".jobs.jsonl.gz"), jobs)
    print(json.dumps({k: v for k, v in out.items() if k != "rules"}, indent=1))
