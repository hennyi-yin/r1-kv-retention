"""T3 v3 evaluation runner: one plan for Task P, Task U and SQuAD, typed checkpoint slots, scoring and coverage.

The 12/6 T2 decision (configs/t2/v31_decision_20261206.json) approves this runner as the v3 replacement for
the M2 launcher in ``scripts/t3/matrix_run.py``. That file, ``t3_run.py`` and ``t3_taskp.py`` are bound into
the T2 training freeze and the T1 gate, so they stay untouched; this file sits outside those source sets and
is bound instead into its own plan record (``sources``).

    plan       Build the job list and its record. ``--split validation`` uses the published validation sets;
               ``--split final`` needs the Task P / Task U freezes and the M2 QA freeze, committed sources,
               and binds the T2 decision, the analysis spec and this runner's source closure.
    preflight  Check a plan without a GPU: job hash, input hashes, the slot -> checkpoint mapping (SHA, stage,
               regime, task, seed, precision, backend, shared initialization) and the prior/oracle inputs.
               Without checkpoint indexes the policy part is reported as pending.
    run        Execute (resumable, shardable). Untrained slots run the RL code path on the shared shock
               initialization and are written with method_id "untrained". Oracle alone reads labels.
    score      Join rows with labels; every unlabeled, unscored or failed row is a failure.
    check      Strict coverage: every planned job has exactly one scored row from the declared checkpoint,
               every policy cell has all three seeds, and nothing outside the plan is present.

Slots are named ``<stage>:<regime>:s<seed>:<best|initial>`` and resolved by matching the T2 index entry's
training setting and policy seed, never by array order. Pilot checkpoints may stand in for main, ablation
and control slots only in a validation plan with ``--pilot-index``; those rows carry ``pilot_substitute``.
"""

import argparse
import json
import platform
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from t3.common import (MODEL_REVISION, ROOT, append_jsonl, dump_json, git_state, load_json, obj_hash,  # noqa: E402
                       read_jsonl, sha256_file, sha256_text)
from t3.runtime import case_random_seed  # noqa: E402

PLAN_SCHEMA = "t3-v3-eval-plan-v1"
T2_DECISION = ROOT / "configs" / "t2" / "v31_decision_20261206.json"
TRAINING_FREEZE = ROOT / "artifacts" / "t2_v31_freeze_20261206" / "training_freeze.json"
PINNED_WEIGHTS = ROOT / "configs" / "t1_native_v2" / "model_assets.json"
IDENTITY_FIELDS = ["schema", "split", "subset", "tasks", "schedules", "slots", "t2_decision", "analysis_spec", "precision",
                   "model_revision", "expected_model_assets", "matrix_hash", "sources"]
SPEC = ROOT / "artifacts" / "t3_v3" / "analysis_spec.json"
M2 = ROOT / "artifacts" / "t3_m2"
FINAL_DIR = ROOT / "data" / "t3_final"
QA_PROMPT, QA_CLOSED = "qa-v1-qwen3-nonthinking-answercue", "qa-closedbook-v1-qwen3-nonthinking-answercue"
QA_CONSTRAINED = ["sink_recent", "k_norm", "random"]  # the frozen M2 QA scope; no QA prior/oracle/ablation added
SYN = {"synthetic_priority": ROOT / "artifacts" / "t3_taskp", "synthetic_code": ROOT / "artifacts" / "t3_tasku"}
TASK_ORDER = ["synthetic_priority", "synthetic_code", "squad_qa"]
POLICY_METHODS = ["rl", "untrained"]
EXPECTED_PRECISION = "bf16"
EXTRA_SOURCES = ["t3_v3_run.py", "t3_tasku.py", "t3_v3_analysis.py"]


# ---------------------------------------------------------------- identities

def sources():
    """The training-freeze source closure plus this runner and the T3 v3 files it reads."""
    from t2v3.contract import source_identity
    files = source_identity()
    for name in EXTRA_SOURCES:
        files[f"scripts/{name}"] = sha256_file(ROOT / "scripts" / name)
    return dict(sorted(files.items()))


def rel(path):
    path = Path(path).resolve()
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def slot_id(stage, regime, seed, which):
    return f"{stage}:{regime}:s{seed}:{which}"


def stage_runs(stage):
    """(regime, seed, training task) of every run T2's contract declares for a stage."""
    from t2v3.contract import matrix
    return [(c["regime"], c["policy_seed"], c["task_id"]) for c in matrix(stage)]


def task_slots(groups):
    """Typed slots for a task's declared checkpoint groups, e.g. {"untrained": {"main": 3}, "rl": {...}}."""
    slots = {}
    for method, by_stage in groups.items():
        for stage, n in by_stage.items():
            runs = stage_runs(stage)
            if method == "untrained":  # one shared initialization per policy seed, taken from the shock run
                runs = [r for r in runs if r[0] == "shock"]
            if len(runs) != n:
                raise SystemExit(f"{method}/{stage}: decisions declare {n} slots, T2's contract has {len(runs)}")
            for regime, seed, task in runs:
                which = "initial" if method == "untrained" else "best"
                slots[slot_id(stage, regime, seed, which)] = {"method_id": method, "stage": stage, "regime": regime,
                                                              "policy_seed": seed, "checkpoint": which,
                                                              "training_task": task}
    return slots


# ---------------------------------------------------------------- task inputs

def _set(folder, pv, split, labels=True):
    folder = Path(folder)
    entry = {"inputs": rel(folder / "inputs.jsonl.gz")}
    if labels:
        entry["labels"] = rel(folder / "labels.jsonl.gz")
    return entry


def task_sets(split):
    """{task_id: {"decisions", "prior", "sets": {prompt_version: {inputs, labels, inputs_hash, labels_hash, cases}}}}."""
    out = {}
    for task, art in SYN.items():
        d = load_json(art / "decisions.json")
        pv = d["prompt_version"]
        if split == "validation":
            folder = art / "data" / "validation" / pv
            man = load_json(folder / "manifest.json")
        else:
            freeze = art / "freeze.json"
            if not freeze.exists():
                raise SystemExit(f"{rel(freeze)} is missing: freeze the {task} final split before a final plan")
            man = load_json(freeze)["final_manifest"]
            folder = FINAL_DIR / pv
        prior = load_json(ROOT / d["position_prior_file"]) if "position_prior_file" in d else load_json(art / "position_prior.json")
        out[task] = {"decisions": binding(art / "decisions.json"),
                     "prior": {"path": rel(art / "position_prior.json"), "scores_hash": prior["scores_hash"]},
                     "sets": {pv: {**_set(folder, pv, split), "inputs_hash": man["inputs_hash"],
                                   "labels_hash": man["labels_hash"], "cases": man["cases"]}}}
    qa = {}
    for pv in (QA_PROMPT, QA_CLOSED):
        if split == "validation":  # the closed-book validation set has no manifest: bind the file contents here
            folder = M2 / "data" / "validation" / pv
            man = load_json(folder / "manifest.json") if (folder / "manifest.json").exists() else file_hashes(folder)
        else:
            man = load_json(M2 / "final_manifest" / f"{pv}.json")
            folder = FINAL_DIR / pv
        qa[pv] = {**_set(folder, pv, split), "inputs_hash": man["inputs_hash"], "labels_hash": man["labels_hash"],
                  "cases": man["cases"]}
    out["squad_qa"] = {"decisions": binding(M2 / "freeze.json"),
                       "sets": qa}
    return out


def rows_hash(rows):
    return "sha256:" + sha256_text(json.dumps(rows, separators=(",", ":"), sort_keys=True))


def file_hashes(folder):
    cases = read_jsonl(Path(folder) / "inputs.jsonl.gz")
    return {"inputs_hash": rows_hash(cases), "labels_hash": rows_hash(read_jsonl(Path(folder) / "labels.jsonl.gz")),
            "cases": len(cases)}


def binding(path):
    """A JSON file the plan depends on: its bytes for the record, its canonical content for the check
    (canonical, so a CRLF/LF checkout on another machine is not mistaken for a change)."""
    return {"path": rel(path), "sha256": sha256_file(path), "canonical": obj_hash(load_json(path))}


def expected_model_assets():
    """The Qwen files the policies were trained against: every audited training backend in the T2 freeze must
    record the same verified_model_assets, and its weights must equal the pinned T1 weight manifest."""
    freeze = load_json(TRAINING_FREEZE)
    seen = [c["backend"]["verified_model_assets"] for c in freeze["pilot_index"]["checkpoints"]]
    pinned = load_json(PINNED_WEIGHTS)["weight_lfs_sha256"]
    if not seen or any(a != seen[0] for a in seen) or seen[0]["verified_weights"] != pinned:
        raise SystemExit("The T2 training freeze does not record one model-asset set matching the pinned weights")
    return {"assets": seen[0], "source": binding(TRAINING_FREEZE), "pinned_weights": binding(PINNED_WEIGHTS)}


def plan_identity(plan):
    """Semantic identity of a plan: jobs plus everything that changes what a row means (data, decisions, priors,
    analysis spec, slots, model assets, sources). Rows and run configurations carry it; resume and coverage require it."""
    return obj_hash({k: plan.get(k) for k in IDENTITY_FIELDS})


def local_model_assets():
    """Hash the inference model folder the way T1/T2 recorded it for training (t1_native.assets)."""
    from t1_native import assets
    from t3.common import model_dir
    try:
        return assets(str(model_dir()))
    except (ValueError, OSError, KeyError) as error:
        raise SystemExit(f"Inference model folder {model_dir()} is not the pinned model: {error}")


def check_bindings(plan):
    """Refuse a stale plan: every entry point calls this through load_plan, before inputs, labels or the model."""
    bound = [("T2 decision", plan["t2_decision"]), ("analysis spec", plan["analysis_spec"]),
             ("T2 training freeze (model assets)", plan["expected_model_assets"]["source"]),
             ("pinned weight manifest", plan["expected_model_assets"]["pinned_weights"])]
    bound += [(f"{task} decisions", t["decisions"]) for task, t in plan["tasks"].items()]
    stale = [name for name, b in bound if obj_hash(load_json(ROOT / b["path"])) != b["canonical"]]
    if obj_hash(load_json(SPEC)) != plan["analysis_spec"]["spec_hash"] or rel(SPEC) != plan["analysis_spec"]["path"]             or rel(T2_DECISION) != plan["t2_decision"]["path"]:
        stale.append("analysis spec / T2 decision location")
    for task, t in plan["tasks"].items():
        if "prior" in t and load_json(ROOT / t["prior"]["path"])["scores_hash"] != t["prior"]["scores_hash"]:
            stale.append(f"{task} position prior")
    if stale:
        raise SystemExit("Stale plan: " + ", ".join(sorted(set(stale))) + " changed since the plan was written; "
                         "write a new plan (a final plan needs a new, recorded freeze)")


def read_set(entry, kind="inputs"):
    path = ROOT / entry[kind]
    if not path.exists():
        hint = "materialize the final split first" if "t3_final" in entry[kind] else "check the artifact"
        raise SystemExit(f"Missing {entry[kind]}; {hint}")
    rows = read_jsonl(path)
    got = "sha256:" + sha256_text(json.dumps(rows, separators=(",", ":"), sort_keys=True))
    if got != entry[f"{kind}_hash"]:
        raise SystemExit(f"{entry[kind]} does not match its frozen {kind} hash")
    return rows


def pick(case_ids, n):
    """n case IDs spread evenly over the set (keeps first/middle/last strata in a short smoke)."""
    if not n or n >= len(case_ids):
        return list(case_ids)
    return [case_ids[round(i * (len(case_ids) - 1) / (n - 1))] for i in range(n)] if n > 1 else case_ids[:1]


# ---------------------------------------------------------------- plan

def task_jobs(task, case_ids, pv, schedules, constrained, slots, references, closed_pv=None):
    by_method = defaultdict(list)
    for sid, s in slots.items():
        by_method[s["method_id"]].append(sid)
    jobs = []
    for cid in case_ids:
        for ref in references:
            jobs.append({"task_id": task, "case_id": cid, "prompt_version": closed_pv if ref == "closed_book" else pv,
                         "method_id": ref, "schedule_id": None, "slot": None, "random_case_seed": None})
        for sch in schedules:
            for m in constrained:
                for sid in (by_method[m] if m in POLICY_METHODS else [None]):
                    jobs.append({"task_id": task, "case_id": cid, "prompt_version": pv, "method_id": m,
                                 "schedule_id": sch, "slot": sid,
                                 "random_case_seed": case_random_seed(cid) if m == "random" else None})
    return jobs


def consistency(decision, spec, p, u, m2):
    """The task decisions, the T2 decision and the analysis spec must describe the same experiment."""
    fr = decision["final_runner"]
    problems = []
    if p["checkpoint_slots"] != fr["task_p_slots"]:
        problems.append("Task P checkpoint slots differ from the T2 decision")
    if u["checkpoint_slots"] != fr["task_u_slots"] or u["checkpoint_slots"].get("rl") != decision["task_u"]["learned_policy_slots"]:
        problems.append("Task U checkpoint slots differ from the T2 decision")
    for name, sch in [("Task P", p["schedules"]), ("Task U", u["schedules"]), ("analysis spec", spec["schedules"]),
                      ("M2 QA", m2["schedules"])]:
        if sch != fr["schedules"]:
            problems.append(f"{name} schedules differ from the T2 decision")
    if spec["validation_selected_baseline"] != decision["primary_baseline"]["method"]:
        problems.append("analysis spec primary baseline differs from the T2 decision")
    if spec.get("task_u_validation_selected_baseline") != decision["task_u"]["equivalence_b"]:
        problems.append("analysis spec Task U baseline differs from the T2 decision")
    if decision["task_u"]["option"] != "a" or [m for m in u["constrained_methods"] if m != "rl"] != decision["task_u"]["constrained_baselines"]:
        problems.append("Task U methods differ from option (a) of the T2 decision")
    if any(x != EXPECTED_PRECISION for x in [p.get("precision", EXPECTED_PRECISION), u["precision"], spec["precision"],
                                              decision["method"]["precision"]]):
        problems.append("precision is not BF16 everywhere")
    if problems:
        raise SystemExit("Plan inputs disagree: " + "; ".join(problems))


def build_plan(split, cases_per_task=None, tasks=None):
    decision, spec = load_json(T2_DECISION), load_json(SPEC)
    p, u = load_json(SYN["synthetic_priority"] / "decisions.json"), load_json(SYN["synthetic_code"] / "decisions.json")
    m2 = load_json(M2 / "freeze.json")["decisions"]
    consistency(decision, spec, p, u, m2)
    sets = task_sets(split)
    qa_slots = task_slots({"rl": {"main": len(m2["training_settings"]) * m2["rl_checkpoints_per_setting"]}})
    layout = {
        "synthetic_priority": (p, p["constrained_methods"], task_slots(p["checkpoint_slots"]), p["reference_methods"]),
        "synthetic_code": (u, u["constrained_methods"], task_slots(u["checkpoint_slots"]), u["reference_methods"]),
        "squad_qa": (None, QA_CONSTRAINED + ["rl"], qa_slots, ["full_cache", "closed_book"]),
    }
    jobs, slots, per_task = [], {}, {}
    for task in (tasks or TASK_ORDER):
        d, constrained, tslots, refs = layout[task]
        pv = d["prompt_version"] if d else QA_PROMPT
        ids = [c["case_id"] for c in read_set(sets[task]["sets"][pv])]
        if split == "final" and len(ids) != (d["final_cases"] if d else m2["qa_final_per_article"] * 24):
            raise SystemExit(f"{task}: final set has {len(ids)} cases")
        if QA_CLOSED in sets[task]["sets"]:
            closed_ids = [c["case_id"] for c in read_set(sets[task]["sets"][QA_CLOSED])]
            if closed_ids != ids:
                raise SystemExit("QA closed-book cases differ from the QA cases")
        ids = pick(ids, cases_per_task)
        tj = task_jobs(task, ids, pv, fr_schedules(decision), constrained, tslots, refs,
                       QA_CLOSED if task == "squad_qa" else None)
        jobs += tj
        for sid, s in tslots.items():
            slots.setdefault(sid, {k: v for k, v in s.items() if k != "method_id"} | {"method_id": s["method_id"]})
            if slots[sid]["method_id"] != s["method_id"]:
                raise SystemExit(f"Slot {sid} is used with two roles")
        per_task[task] = {"cases": len(ids), "jobs": len(tj), "case_ids_hash": obj_hash(ids),
                          "slots": sorted(tslots), "methods": constrained, "references": refs}
    plan = {"schema": PLAN_SCHEMA, "split": split, "subset": cases_per_task,
            "tasks": {t: {**sets[t], **per_task[t]} for t in per_task},
            "schedules": fr_schedules(decision), "slots": dict(sorted(slots.items())),
            "t2_decision": {**binding(T2_DECISION),
                            "decision_id": decision["decision_id"], "task_u_option": decision["task_u"]["option"]},
            "analysis_spec": {**binding(SPEC), "spec_hash": obj_hash(spec)},
            "resolved_pending": {"task_u_equivalence": "option (a) per the T2 decision: rl:control:fixed vs "
                                 "sink_recent, early/late, +/-5 pp; no Task P policies on Task U"},
            "precision": EXPECTED_PRECISION, "model_revision": MODEL_REVISION, "expected_model_assets": expected_model_assets(),
            "jobs": len(jobs), "jobs_by_task_method": dict(sorted(Counter(f"{j['task_id']}|{j['method_id']}" for j in jobs).items())),
            "join_key": ["task_id", "case_id", "prompt_version", "method_id", "schedule_id", "slot"],
            "matrix_hash": obj_hash(jobs), "git": git_state(), "sources": sources(),
            "final_results_viewed": False}
    plan["plan_id"] = plan_identity(plan)
    return plan, jobs


def fr_schedules(decision):
    return decision["final_runner"]["schedules"]


def jobs_path(plan_path):
    return Path(plan_path).with_suffix(".jobs.jsonl.gz")


def cmd_plan(args):
    from t3.common import write_jsonl
    plan, jobs = build_plan(args.split, args.cases, args.tasks)
    if args.split == "final":
        if args.cases or args.tasks:
            raise SystemExit("A final plan covers every case of every task")
        if plan["git"]["dirty_tracked_sources"] and not args.allow_dirty:
            raise SystemExit("Commit the sources before writing the final plan")
    out = Path(args.output)
    if out.exists() and args.split == "final" and not args.force:
        raise SystemExit(f"{out} exists; a final plan is written once")
    dump_json(out, plan)
    write_jsonl(jobs_path(out), jobs)
    print(json.dumps({k: plan[k] for k in ("split", "jobs", "jobs_by_task_method", "matrix_hash")}, indent=1))


def load_plan(path):
    plan = load_json(path)
    if plan.get("schema") != PLAN_SCHEMA:
        raise SystemExit("Not a v3 evaluation plan")
    jobs = read_jsonl(jobs_path(path))
    if obj_hash(jobs) != plan["matrix_hash"]:
        raise SystemExit("Job list does not match the plan's matrix hash")
    for j in jobs:
        if j["method_id"] == "random" and j["random_case_seed"] != case_random_seed(j["case_id"]):
            raise SystemExit(f"Random seed differs from the T3 convention for {j['case_id']}")
        if (j["slot"] is not None) != (j["method_id"] in POLICY_METHODS) or (j["slot"] and plan["slots"][j["slot"]]["method_id"] != j["method_id"]):
            raise SystemExit(f"Job slot does not match its method: {j}")
    if plan.get("plan_id") != plan_identity(plan):
        raise SystemExit("Plan identity does not match its contents (edited plan or pre-identity plan); write a new plan")
    check_bindings(plan)
    return plan, jobs


# ---------------------------------------------------------------- checkpoints

def _load_payload(path):
    """T2's strict loader (regenerates and compares the fixed projection); returns the checkpoint payload."""
    from t2v3.training import load_policy
    return load_policy(path, "cpu")[1]


def _initial_weights(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=True)["policy"]


def _locate(entry, which, root):
    key = "checkpoint" if which == "best" else "initial_checkpoint"
    path = Path(entry[f"{key}_path"])
    if not path.exists() and root:
        path = Path(root) / entry["run_id"] / Path(str(entry[f"{key}_path"]).replace("\\", "/")).name
    if not path.exists():
        raise SystemExit(f"Missing checkpoint file for {entry['run_id']} ({which}): {path}")
    return path.resolve(), entry[f"{key}_sha256"]


def read_index(path, stage):
    from t2v3.contract import VERSION
    from t2v3.storage import TRAINER_VERSION
    index = load_json(path)
    if "pilot_index" in index and stage == "pilot":
        index = index["pilot_index"]  # the T2 training freeze carries the audited pilot index
    if index.get("schema_version") != VERSION or index.get("trainer_version") != TRAINER_VERSION:
        raise SystemExit(f"{path}: not a {VERSION}/{TRAINER_VERSION} checkpoint index")
    if index.get("stage") != stage:
        raise SystemExit(f"{path}: index stage is {index.get('stage')}, expected {stage}")
    rows = index["checkpoints"]
    if index.get("expected") != len(stage_runs(stage)) or len(rows) != index["expected"]:
        raise SystemExit(f"{path}: {len(rows)} entries, T2's contract declares {len(stage_runs(stage))} {stage} runs")
    if not index.get("pass") or any(r.get("status") != "complete" for r in rows):
        raise SystemExit(f"{path}: the {stage} audit is incomplete; no partial index enters the evaluation")
    keys = [(r["training_setting"], r["policy_seed"]) for r in rows]
    if len(set(keys)) != len(keys) or set(keys) != {(g, s) for g, s, _ in stage_runs(stage)}:
        raise SystemExit(f"{path}: setting/seed coverage differs from T2's {stage} contract")
    return index


def resolve_slots(plan, needed, indexes, pilot_index=None, root=None):
    """Map each needed slot to a verified checkpoint file. Returns (slots, report)."""
    by_stage = {}
    for stage, path in (indexes or {}).items():
        by_stage[stage] = (read_index(path, stage), path)
    pilot = None
    if pilot_index:
        if plan["split"] != "validation":
            raise SystemExit("Pilot checkpoints may stand in only for a validation plan")
        pilot = (read_index(pilot_index, "pilot"), pilot_index)
    resolved, pending = {}, []
    for sid in sorted(needed):
        s = plan["slots"][sid]
        substitute = s["stage"] not in by_stage
        if substitute and pilot is None:
            pending.append(sid)
            continue
        index, ipath = pilot if substitute else by_stage[s["stage"]]
        if substitute:  # same regime when the pilot has it, else the shock pilot (engineering smoke only)
            regimes = {r["training_setting"] for r in index["checkpoints"]}
            want = (s["regime"] if s["regime"] in regimes else "shock", index["checkpoints"][0]["policy_seed"])
        else:
            want = (s["regime"], s["policy_seed"])
        entry = [r for r in index["checkpoints"] if (r["training_setting"], r["policy_seed"]) == want]
        if len(entry) != 1:
            raise SystemExit(f"{sid}: {len(entry)} index entries for setting/seed {want}")
        entry = entry[0]
        path, sha = _locate(entry, s["checkpoint"], root)
        if sha256_file(path) != sha:
            raise SystemExit(f"{sid}: checkpoint hash differs from the audited index ({path})")
        payload = _load_payload(path)
        config, backend = payload["config"], payload["backend"]
        problems = []
        if payload.get("schema_version") != index["schema_version"]:
            problems.append("schema")
        if backend.get("mock_NOT_LLM") or backend.get("backend") != "qwen_cuda" or backend.get("model_revision") != MODEL_REVISION:
            problems.append("CPU/mock or unpinned backend")
        if config.get("precision") != EXPECTED_PRECISION or backend.get("precision") != EXPECTED_PRECISION:
            problems.append(f"precision {config.get('precision')}/{backend.get('precision')}")
        if payload.get("config_sha256") != entry["config_sha256"] or backend != entry["backend"]:
            problems.append("payload differs from its index entry")
        if backend.get("verified_model_assets") != plan["expected_model_assets"]["assets"]:
            problems.append("trained against different model assets")
        if config["run_id"] != entry["run_id"] or (config["regime"], config["policy_seed"]) != want:
            problems.append("run/setting/seed")
        if s["checkpoint"] == "best" and payload["completed_updates"] != entry["selection_update"]:
            problems.append("not the selected update")
        if s["checkpoint"] == "initial" and payload["completed_updates"] != 0:
            problems.append("initial checkpoint has updates")
        if not substitute:
            if config["stage"] != s["stage"] or config["task_id"] != s["training_task"]:
                problems.append("stage/training task")
            if config["content_features"] != (s["stage"] != "ablation"):
                problems.append("content-feature mask")
        elif config["stage"] != "pilot":
            problems.append("stand-in is not a pilot checkpoint")
        if problems:
            raise SystemExit(f"{sid} ({path.name} of {entry['run_id']}): " + ", ".join(problems))
        resolved[sid] = {"path": path, "checkpoint_id": f"{config['run_id']}-{path.stem}", "checkpoint_sha256": sha,
                         "run_id": config["run_id"], "training_stage": config["stage"], "training_setting": config["regime"],
                         "policy_seed": config["policy_seed"], "training_task": config["task_id"],
                         "precision": config["precision"], "completed_updates": payload["completed_updates"],
                         "index": {"path": rel(ipath), "sha256": sha256_file(ipath)}, "pilot_substitute": substitute}
    shared = shared_initialization(plan, resolved, by_stage, root)
    report = {"resolved": len(resolved), "pending": pending, "pilot_substitutes": sorted(k for k, v in resolved.items() if v["pilot_substitute"]),
              "shared_initialization": shared}
    return resolved, report


def shared_initialization(plan, resolved, by_stage, root):
    """Each seed's initialization is one state shared by the three main settings (not three independent seeds)."""
    import torch
    if "main" not in by_stage:
        return "pending: main index not supplied"
    index = by_stage["main"][0]
    out = {}
    for seed in sorted({r["policy_seed"] for r in index["checkpoints"]}):
        states = []
        for r in index["checkpoints"]:
            if r["policy_seed"] == seed:
                path, sha = _locate(r, "initial", root)
                if sha256_file(path) != sha:
                    raise SystemExit(f"Initial checkpoint hash differs for {r['run_id']}")
                states.append((r["training_setting"], _initial_weights(path)))
        ref = states[0][1]
        same = all(set(w) == set(ref) and all(torch.equal(w[k], ref[k]) for k in ref) for _, w in states)
        if not same:
            raise SystemExit(f"Seed {seed}: the main settings do not share one initialization")
        out[str(seed)] = sorted(g for g, _ in states)
    return out


def parse_indexes(items):
    out = {}
    for item in items or []:
        stage, _, path = item.partition("=")
        if stage not in ("main", "ablation", "control") or not path:
            raise SystemExit("--index takes stage=path with stage main, ablation or control")
        out[stage] = path
    return out


# ---------------------------------------------------------------- preflight / run

def verify_inputs(plan, jobs):
    cases = {}
    for task, t in plan["tasks"].items():
        for pv, entry in t["sets"].items():
            for c in read_set(entry):
                if c["split"] != plan["split"] or c["task_id"] != task or c["prompt_version"] != pv:
                    raise SystemExit(f"{entry['inputs']}: case {c['case_id']} is not {plan['split']}/{task}/{pv}")
                cases[(c["case_id"], pv)] = c
    missing = {(j["case_id"], j["prompt_version"]) for j in jobs} - set(cases)
    if missing:
        raise SystemExit(f"{len(missing)} job cases absent from the inputs, e.g. {sorted(missing)[:3]}")
    return cases


def scored_inputs(plan, jobs):
    """Block scores per (task, case) for position_prior (train-only prior) and oracle (privileged labels)."""
    from t3.baselines import block_scores
    out = {}
    for task in {j["task_id"] for j in jobs if j["method_id"] in ("position_prior", "oracle")}:
        t = plan["tasks"][task]
        prior = load_json(ROOT / t["prior"]["path"])
        if prior["scores_hash"] != t["prior"]["scores_hash"]:
            raise SystemExit(f"{task}: position prior differs from the plan")
        oracle_cases = {j["case_id"] for j in jobs if j["task_id"] == task and j["method_id"] == "oracle"}
        labels = {}
        if oracle_cases:  # labels are read only to build the privileged oracle reference
            (pv, entry), = t["sets"].items()
            labels = {l["case_id"]: l for l in read_set(entry, "labels")}
        for j in jobs:
            if j["task_id"] == task and j["method_id"] == "position_prior":
                out[(task, j["case_id"], "position_prior")] = block_scores("position_prior", None, prior)
            elif j["task_id"] == task and j["method_id"] == "oracle":
                out[(task, j["case_id"], "oracle")] = block_scores("oracle", labels[j["case_id"]], prior)
    return out


def select(jobs, shard, limit):
    if shard:
        i, n = map(int, shard.split("/"))
        if not 1 <= i <= n:
            raise SystemExit("--shard must be i/n with 1 <= i <= n")
        jobs = jobs[i - 1::n]
    return jobs[:limit] if limit else jobs


def needed_slots(jobs):
    return {j["slot"] for j in jobs if j["slot"]}


def cmd_preflight(args):
    plan, jobs = load_plan(args.plan)
    report = {"plan": rel(args.plan), "split": plan["split"], "matrix_hash": plan["matrix_hash"], "jobs": len(jobs),
              "jobs_by_task_method": plan["jobs_by_task_method"]}
    report["sources_match_plan"] = sources() == plan["sources"]
    if plan["split"] == "final" and not report["sources_match_plan"]:
        raise SystemExit("Sources changed since the final plan was written")
    report["bindings"] = "T2 decision, analysis spec, task decisions, priors and model-asset contract match the plan"
    report["plan_id"] = plan["plan_id"]
    if local_model_assets() != plan["expected_model_assets"]["assets"]:
        raise SystemExit("Local model assets differ from the audited training assets")
    report["model_assets_match_training"] = True
    cases = verify_inputs(plan, jobs)
    report["cases_verified"] = len(cases)
    scores = scored_inputs(plan, jobs)
    report["block_scores"] = dict(Counter(k[2] for k in scores))
    slots, slot_report = resolve_slots(plan, needed_slots(jobs), parse_indexes(args.index), args.pilot_index, args.checkpoint_root)
    report["checkpoints"] = slot_report
    report["slots"] = {sid: {k: v for k, v in s.items() if k not in ("path", "index")} for sid, s in slots.items()}
    report["roles"] = dict(Counter(plan["slots"][sid]["method_id"] + ":" + plan["slots"][sid]["stage"] for sid in needed_slots(jobs)))
    report["status"] = "pending_checkpoints" if slot_report["pending"] else "ready"
    if args.output:
        dump_json(args.output, report)
    print(json.dumps({k: v for k, v in report.items() if k != "slots"}, indent=1))


def cmd_run(args):
    import torch
    from t1.runtime import forward
    from t3.common import load_model, load_tokenizer, model_identity, tokenizer_identity
    from t3.policy import load_checkpoint
    from t3.runtime import run_episode

    plan, jobs = load_plan(args.plan)
    git = git_state()
    if plan["split"] == "final":
        if not args.allow_final:
            raise SystemExit("This is the final plan; pass --allow-final to run it")
        if git["dirty_tracked_sources"] or sources() != plan["sources"]:
            raise SystemExit("Final rows must come from the committed sources bound in the plan")
    jobs = select(jobs, args.shard, args.limit)
    cases = verify_inputs(plan, jobs)
    scores = scored_inputs(plan, jobs)
    slots, slot_report = resolve_slots(plan, needed_slots(jobs), parse_indexes(args.index), args.pilot_index, args.checkpoint_root)
    if slot_report["pending"]:
        raise SystemExit(f"No checkpoint for slots {slot_report['pending']}; supply the T2 indexes")

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    results_path = out / "results.jsonl"
    done = set()
    if results_path.exists():
        previous_rows = read_jsonl(results_path)
        foreign = {r.get("plan_id") for r in previous_rows} - {plan["plan_id"]}
        if foreign:  # rows from another plan identity (e.g. a changed prior) are never reused
            raise SystemExit(f"{results_path} holds rows of another plan identity {sorted(map(str, foreign))[:2]}; use a fresh output")
        done = {job_key(r) for r in previous_rows if r["status"] == "ok"}
    assets = local_model_assets()
    if assets != plan["expected_model_assets"]["assets"]:
        raise SystemExit("Local model assets differ from the audited training assets; refuse to evaluate under the pinned label")
    tok = load_tokenizer()
    model = load_model(precision=EXPECTED_PRECISION)
    if next(model.parameters()).dtype != torch.bfloat16:
        raise SystemExit("Model is not BF16")
    policies = {}
    for sid, s in slots.items():
        if s["path"] not in policies:
            policy, info = load_checkpoint(str(s["path"]), "cuda")
            if info["checkpoint_sha256"] != s["checkpoint_sha256"] or info["checkpoint_id"] != s["checkpoint_id"]:
                raise SystemExit(f"Loaded checkpoint identity differs for {sid}")
            policies[s["path"]] = policy

    run_id = args.run_id or f"{plan['split']}-v3"
    shard = f"_shard{args.shard.replace('/', 'of')}" if args.shard else ""
    config = {"run_id": run_id, "plan": rel(args.plan), "plan_id": plan["plan_id"], "matrix_hash": plan["matrix_hash"],
              "split": plan["split"], "model_assets": assets,
              "shard": args.shard, "limit": args.limit, "precision": EXPECTED_PRECISION, "jobs_in_this_run": len(jobs),
              "inputs": {t: v["sets"] for t, v in plan["tasks"].items()},
              "checkpoint_slots": {sid: {k: (str(v) if k == "path" else v) for k, v in s.items() if k != "path"} for sid, s in slots.items()},
              "git": git, "sources": sources(), "model": model_identity(), "tokenizer": tokenizer_identity(tok),
              "torch": torch.__version__, "transformers": __import__("transformers").__version__,
              "gpu": torch.cuda.get_device_name(), "python": platform.python_version(),
              "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    config_path = out / f"run_config_{run_id}{shard}.json"
    if results_path.exists() and done:
        if not config_path.exists():
            raise SystemExit("Existing results lack their run configuration; use a fresh output folder")
        previous = load_json(config_path)
        keys = ["run_id", "plan_id", "matrix_hash", "precision", "inputs", "checkpoint_slots", "sources", "model",
                "model_assets", "tokenizer", "torch", "transformers", "gpu"]
        if any(previous.get(k) != config.get(k) for k in keys):
            raise SystemExit("Resume provenance differs (source/data/checkpoint/model/precision); use a fresh output")
    dump_json(config_path, config)
    todo = [j for j in jobs if job_key(j) not in done]
    print(f"{len(jobs)} jobs in this run, {len(jobs) - len(todo)} already complete", flush=True)
    for n, j in enumerate(todo):
        s = slots.get(j["slot"]) if j["slot"] else None
        base = {"run_id": run_id, "run_config_id": config_path.name, "plan_id": plan["plan_id"], "plan_matrix_hash": plan["matrix_hash"],
                "checkpoint_slot": j["slot"], "code_commit": git["commit"], "model_revision": MODEL_REVISION,
                "case_manifest_id": j["prompt_version"], "execution_method": "rl" if s else j["method_id"],
                **({k: s[k] for k in ("checkpoint_id", "checkpoint_sha256", "training_stage", "training_setting",
                                      "policy_seed", "training_task", "pilot_substitute")} | {"training_precision": s["precision"]}
                   if s else {"checkpoint_id": None})}
        case = cases[(j["case_id"], j["prompt_version"])]
        row = None
        for attempt in range(args.retries + 1):
            try:
                row = run_episode(model, tok, case, j["schedule_id"] or "unconstrained", "rl" if s else j["method_id"],
                                  policies[s["path"]] if s else None, forward_fn=forward,
                                  block_scores=scores.get((j["task_id"], j["case_id"], j["method_id"])))
                if j["method_id"] == "random" and row["random_case_seed"] != j["random_case_seed"]:
                    raise RuntimeError("runtime seed differs from the plan seed")
                if row["policy_calls_after_prefix"]:
                    raise RuntimeError("policy called after the prefix freeze")
                row.update(base, method_id=j["method_id"], attempts=attempt + 1)
                break
            except Exception as error:  # infrastructure failure: recorded, retried, never dropped
                row = {**base, "case_id": j["case_id"], "task_id": j["task_id"], "split": plan["split"],
                       "prompt_version": j["prompt_version"], "schedule_id": j["schedule_id"], "method_id": j["method_id"],
                       "status": "error", "error": f"{type(error).__name__}: {error}", "attempts": attempt + 1,
                       "traceback": traceback.format_exc(limit=4)}
                if attempt < args.retries:
                    append_jsonl(results_path, row)
        append_jsonl(results_path, row)
        if n % args.log_every == 0 or row["status"] != "ok":
            print(json.dumps({k: row.get(k) for k in ["task_id", "case_id", "method_id", "schedule_id", "checkpoint_slot", "status"]}
                             | {"done": n + 1, "of": len(todo), "ms": round(row.get("timings_ms", {}).get("total", 0))}), flush=True)


def job_key(r):
    return (r["task_id"], r["case_id"], r["prompt_version"], r["method_id"], r.get("schedule_id"),
            r.get("slot", r.get("checkpoint_slot")))


# ---------------------------------------------------------------- score / check

def cmd_score(args):
    from t3.common import write_jsonl
    from t3.scoring import score
    plan, _ = load_plan(args.plan)
    labels = {}
    for t in plan["tasks"].values():
        for pv, entry in t["sets"].items():
            for l in read_set(entry, "labels"):
                labels[(l["case_id"], pv)] = l
    rows = [r for p in args.results for r in read_jsonl(p)]
    scored, counts = [], Counter()
    for r in rows:
        if r.get("plan_id") != plan["plan_id"]:  # a row of another plan identity is never scored under this plan
            counts["stale_plan_rows"] += 1
            continue
        if r["status"] != "ok":
            counts["error_rows"] += 1
            continue
        label = labels.get((r["case_id"], r["prompt_version"]))
        if label is None or label["split"] != r["split"] or label["task_id"] != r["task_id"]:
            counts["unlabeled"] += 1
            continue
        if label["context_hash"] != r["context_hash"]:
            raise SystemExit(f"Context hash mismatch for {r['case_id']}")
        ev = label.get("evidence_token_span")
        kept = set(r.get("prefix_kept_positions") or [])
        scored.append({**r, **score(r["task_id"], r["prediction_raw"], label["gold_aliases"]),
                       "evidence_retained": all(p in kept for p in range(ev[0], ev[1])) if ev and r["method_id"] != "closed_book" else None,
                       "position_stratum": label.get("position_stratum"), "article_id": label.get("article_id"),
                       "target_record_index": label.get("target_record_index"),
                       "evidence_in_protected_tail": label.get("evidence_in_protected_tail")})
    write_jsonl(args.output, scored)
    report = {"rows": len(rows), "scored": len(scored), **counts}
    print(json.dumps(report))
    if counts["unlabeled"] or counts["stale_plan_rows"]:
        raise SystemExit(1)


def coverage(plan, jobs, rows, configs):
    """Failure counts of the join between the plan's jobs and the scored rows."""
    fails = Counter()
    planned = {job_key(j): j for j in jobs}
    found = defaultdict(list)
    for r in rows:
        if r.get("status") != "ok" or "exact_match" not in r:
            fails["unscored"] += 1
            continue
        if r.get("plan_id") != plan["plan_id"]:  # rows of another plan identity never count toward coverage
            fails["stale_plan_rows"] += 1
            continue
        key = job_key(r)
        if key not in planned:
            fails["outside_plan"] += 1
            continue
        found[key].append(r)
        config = configs.get(r.get("run_config_id"))
        if config is None or config.get("plan_id") != plan["plan_id"] or config.get("matrix_hash") != plan["matrix_hash"]:
            fails["missing_or_foreign_run_config"] += 1
            continue
        if config.get("model_assets") != plan["expected_model_assets"]["assets"]:
            fails["wrong_model_assets"] += 1
        if config.get("precision") != EXPECTED_PRECISION:
            fails["run_not_bf16"] += 1
        if r["checkpoint_slot"]:
            s = config["checkpoint_slots"].get(r["checkpoint_slot"], {})
            if (r.get("checkpoint_sha256") != s.get("checkpoint_sha256") or r.get("checkpoint_id") != s.get("checkpoint_id")
                    or r.get("training_precision") != EXPECTED_PRECISION):
                fails["wrong_checkpoint"] += 1
            if plan["split"] == "final" and r.get("pilot_substitute"):
                fails["pilot_in_final"] += 1
        if r["method_id"] == "oracle" and not r.get("privileged_labels_used"):
            fails["oracle_unmarked"] += 1
        if r["method_id"] not in ("oracle",) and r.get("privileged_labels_used"):
            fails["labels_outside_oracle"] += 1
    fails["missing"] = sum(1 for k in planned if not found.get(k))
    fails["duplicate"] = sum(len(v) - 1 for v in found.values() if len(v) > 1)
    # every policy cell (task, case, role:stage:regime, schedule) must hold all of its declared seeds
    expect, seen = defaultdict(set), defaultdict(set)
    for k, j in planned.items():
        if j["slot"]:
            s = plan["slots"][j["slot"]]
            cell = (j["task_id"], j["case_id"], j["method_id"], s["stage"], s["regime"], j["schedule_id"])
            expect[cell].add(s["policy_seed"])
            if found.get(k):
                seen[cell].add(found[k][0]["policy_seed"] if not found[k][0].get("pilot_substitute") else s["policy_seed"])
    fails["policy_cells_missing_seeds"] = sum(1 for c in expect if seen[c] != expect[c])
    return {k: v for k, v in fails.items()}


def cmd_check(args):
    plan, jobs = load_plan(args.plan)
    rows = [r for p in args.scored for r in read_jsonl(p)]
    configs = {}
    for p in map(Path, args.run_configs):
        for f in (sorted(p.glob("run_config_*.json")) if p.is_dir() else [p]):
            configs[f.name] = load_json(f)
    fails = coverage(plan, jobs, rows, configs)
    report = {"plan": rel(args.plan), "matrix_hash": plan["matrix_hash"], "jobs": len(jobs), "rows": len(rows),
              "failures": fails, "pass": not any(fails.values())}
    if args.output:
        dump_json(args.output, report)
    print(json.dumps(report, indent=1))
    if not report["pass"]:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--split", choices=["validation", "final"], required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--cases", type=int, help="validation smoke: this many cases per task, spread over the set")
    p.add_argument("--tasks", nargs="+", choices=TASK_ORDER)
    p.add_argument("--allow-dirty", action="store_true", help="dry runs only")
    p.add_argument("--force", action="store_true")
    for name in ("preflight", "run"):
        x = sub.add_parser(name)
        x.add_argument("--plan", required=True)
        x.add_argument("--index", action="append", help="stage=path to a passing T2 v3 checkpoint index")
        x.add_argument("--pilot-index", help="validation plans only: T2 pilot index (or training freeze) as stand-ins")
        x.add_argument("--checkpoint-root", help="folder holding <run_id>/<file>.pt when index paths are from another machine")
        if name == "preflight":
            x.add_argument("--output")
        else:
            x.add_argument("--output", required=True)
            x.add_argument("--run-id")
            x.add_argument("--shard")
            x.add_argument("--limit", type=int)
            x.add_argument("--retries", type=int, default=2)
            x.add_argument("--log-every", type=int, default=50)
            x.add_argument("--allow-final", action="store_true")
    s = sub.add_parser("score")
    s.add_argument("--plan", required=True)
    s.add_argument("--results", nargs="+", required=True)
    s.add_argument("--output", required=True)
    c = sub.add_parser("check")
    c.add_argument("--plan", required=True)
    c.add_argument("--scored", nargs="+", required=True)
    c.add_argument("--run-configs", nargs="+", required=True)
    c.add_argument("--output")
    args = ap.parse_args()
    {"plan": cmd_plan, "preflight": cmd_preflight, "run": cmd_run, "score": cmd_score, "check": cmd_check}[args.cmd](args)


if __name__ == "__main__":
    main()
