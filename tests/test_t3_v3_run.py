"""v3 evaluation runner: typed slots, plan layout, checkpoint resolution with fault injection, strict coverage."""
import copy
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import t3_v3_run as R  # noqa: E402
from t2.protocol import POLICY_SEEDS, REGIMES  # noqa: E402

P = json.loads((ROOT / "artifacts" / "t3_taskp" / "decisions.json").read_text(encoding="utf-8"))
U = json.loads((ROOT / "artifacts" / "t3_tasku" / "decisions.json").read_text(encoding="utf-8"))
ASSETS = R.expected_model_assets()["assets"]
BACKEND = {"backend": "qwen_cuda", "precision": "bf16", "model_revision": R.MODEL_REVISION, "verified_model_assets": ASSETS}


def test_slots_are_typed_and_follow_the_t2_contract():
    p = R.task_slots(P["checkpoint_slots"])
    assert len(p) == 18 and Counter(s["method_id"] for s in p.values()) == {"rl": 15, "untrained": 3}
    assert {k for k, s in p.items() if s["method_id"] == "untrained"} == {f"main:shock:s{x}:initial" for x in POLICY_SEEDS}
    assert {k for k in p if k.startswith("main:") and k.endswith(":best")} == {f"main:{g}:s{x}:best" for g in REGIMES for x in POLICY_SEEDS}
    assert all(s["training_task"] == "synthetic_code" for k, s in p.items() if k.startswith("control:"))
    assert set(R.task_slots(U["checkpoint_slots"])) == {f"control:fixed:s{x}:best" for x in POLICY_SEEDS}
    with pytest.raises(SystemExit):
        R.task_slots({"rl": {"main": 8}})


def test_validation_plan_layout_matches_the_declared_matrix():
    plan, jobs = R.build_plan("validation")
    per = {t: v["jobs"] for t, v in plan["tasks"].items()}
    assert per == {"synthetic_priority": 24 * (1 + 5 * (5 + 15 + 3)), "synthetic_code": 24 * (1 + 5 * (4 + 3)),
                   "squad_qa": 48 * (2 + 5 * (3 + 9))}
    assert len({R.job_key(j) for j in jobs}) == len(jobs)
    assert plan["matrix_hash"] == R.obj_hash(jobs) and plan["resolved_pending"] and plan["t2_decision"]["task_u_option"] == "a"
    u_methods = {j["method_id"] for j in jobs if j["task_id"] == "synthetic_code"}
    assert "oracle" not in u_methods and "untrained" not in u_methods
    assert {j["prompt_version"] for j in jobs if j["method_id"] == "closed_book"} == {R.QA_CLOSED}
    assert not {j["method_id"] for j in jobs if j["task_id"] == "squad_qa"} & {"position_prior", "oracle", "untrained"}
    small, _ = R.build_plan("validation", 2)
    assert all(v["cases"] == 2 for v in small["tasks"].values())


def test_plan_refuses_disagreeing_decisions(monkeypatch):
    real = R.load_json

    def edited(path):
        d = real(path)
        if Path(path) == R.T2_DECISION:
            d = copy.deepcopy(d)
            d["final_runner"]["task_p_slots"]["rl"]["ablation"] = 2
        return d
    monkeypatch.setattr(R, "load_json", edited)
    with pytest.raises(SystemExit, match="Task P checkpoint slots"):
        R.build_plan("validation", 1)


# ---------------------------------------------------------------- checkpoint resolution

def fake_stage(tmp_path, stage, payloads, shuffle=True, precision="bf16", init_weights=None):
    """A passing T2-style index for one stage with real files whose payloads the loader stub returns."""
    import torch
    rows = []
    for regime, seed, task in R.stage_runs(stage):
        run = f"v3-{stage}-{regime}-s{seed}"
        folder = tmp_path / run
        folder.mkdir(parents=True, exist_ok=True)
        entry = {"run_id": run, "checkpoint_id": run + "-best", "training_setting": regime, "policy_seed": seed,
                 "status": "complete", "config_sha256": "c" + run, "selection_update": 40, "backend": BACKEND}
        for which, updates in (("best", 40), ("initial", 0)):
            path = folder / f"{which}.pt"
            path.write_bytes(f"{run}/{which}".encode())
            key = "checkpoint" if which == "best" else "initial_checkpoint"
            entry |= {f"{key}_path": str(path), f"{key}_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            payloads[str(path.resolve())] = {
                "schema_version": "t2-t3-prefix-v3", "config_sha256": "c" + run, "backend": dict(BACKEND, precision=precision),
                "completed_updates": updates,
                "config": {"run_id": run, "stage": stage, "regime": regime, "policy_seed": seed, "task_id": task,
                           "precision": precision, "content_features": stage != "ablation"}}
            init_weights[str(path.resolve())] = {"w": torch.full((2,), float(seed))}
        rows.append(entry)
    if shuffle:
        rows.reverse()
    from t2v3.contract import VERSION
    from t2v3.storage import TRAINER_VERSION
    index = {"schema_version": VERSION, "trainer_version": TRAINER_VERSION, "stage": stage, "expected": len(rows),
             "checkpoints": rows, "pass": True}
    path = tmp_path / f"{stage}_index.json"
    path.write_text(json.dumps(index), encoding="utf-8")
    return path


@pytest.fixture
def world(tmp_path, monkeypatch):
    payloads, weights = {}, {}
    monkeypatch.setattr(R, "_load_payload", lambda p: copy.deepcopy(payloads[str(Path(p).resolve())]))
    monkeypatch.setattr(R, "_initial_weights", lambda p: weights[str(Path(p).resolve())])
    idx = {s: str(fake_stage(tmp_path, s, payloads, init_weights=weights)) for s in ("main", "ablation", "control")}
    plan, jobs = R.build_plan("validation", 1, ["synthetic_priority"])
    return plan, jobs, idx, payloads, tmp_path


def test_slots_resolve_by_setting_and_seed_not_order(world):
    plan, jobs, idx, _, _ = world
    slots, report = R.resolve_slots(plan, R.needed_slots(jobs), idx)
    assert report["resolved"] == 18 and not report["pending"] and not report["pilot_substitutes"]
    assert set(report["shared_initialization"]) == {str(x) for x in POLICY_SEEDS}
    for sid, s in slots.items():
        stage, regime, seed, which = sid.split(":")
        assert (s["training_stage"], s["training_setting"], f"s{s['policy_seed']}") == (stage, regime, seed)
        assert s["checkpoint_id"] == f"v3-{stage}-{regime}-{seed}-{which}"
    assert slots["control:fixed:s7917:best"]["training_task"] == "synthetic_code"


@pytest.mark.parametrize("fault, message", [
    ("hash", "hash differs"), ("precision", "precision"), ("mock", "CPU/mock"), ("stage", "stage/training task"),
    ("ablation_content", "content-feature"), ("not_selected", "selected update"), ("incomplete", "incomplete"),
    ("missing_seed", "coverage"), ("wrong_stage_index", "index stage"), ("init_differs", "share one initialization")])
def test_resolution_rejects_faults(world, fault, message, monkeypatch):
    import torch
    plan, jobs, idx, payloads, tmp = world
    main = json.loads(Path(idx["main"]).read_text(encoding="utf-8"))
    first = main["checkpoints"][0]
    best = str(Path(first["checkpoint_path"]).resolve())
    if fault == "hash":
        Path(best).write_bytes(b"tampered")
    elif fault == "precision":
        payloads[best]["config"]["precision"] = "fp16"
    elif fault == "mock":
        payloads[best]["backend"]["mock_NOT_LLM"] = True
    elif fault == "stage":
        payloads[best]["config"]["stage"] = "pilot"
    elif fault == "ablation_content":
        abl = json.loads(Path(idx["ablation"]).read_text(encoding="utf-8"))["checkpoints"][0]
        payloads[str(Path(abl["checkpoint_path"]).resolve())]["config"]["content_features"] = True
    elif fault == "not_selected":
        payloads[best]["completed_updates"] = 48
    elif fault == "incomplete":
        first["status"] = "incomplete_or_invalid"
    elif fault == "missing_seed":
        main["checkpoints"][1] = dict(main["checkpoints"][0])
    elif fault == "wrong_stage_index":
        idx["main"] = idx["ablation"]
    elif fault == "init_differs":
        old = R._initial_weights
        target = str(Path([r for r in main["checkpoints"] if r["training_setting"] == "fixed"][0]["initial_checkpoint_path"]).resolve())
        monkeypatch.setattr(R, "_initial_weights", lambda p: {"w": torch.zeros(2)} if str(Path(p).resolve()) == target else old(p))
    if fault in ("incomplete", "missing_seed"):
        Path(idx["main"]).write_text(json.dumps(main), encoding="utf-8")
    with pytest.raises(SystemExit, match=message):
        R.resolve_slots(plan, R.needed_slots(jobs), idx)


def test_pilot_stand_ins_only_for_validation(world, tmp_path, monkeypatch):
    plan, jobs, _, payloads, _ = world
    weights = {}
    pilot = fake_stage(tmp_path / "p", "pilot", payloads, init_weights=weights)
    slots, report = R.resolve_slots(plan, R.needed_slots(jobs), {}, str(pilot))
    assert len(report["pilot_substitutes"]) == 18 and all(s["pilot_substitute"] for s in slots.values())
    assert slots["main:episode_random:s15511:best"]["run_id"] == "v3-pilot-shock-s7917"
    assert slots["control:fixed:s7917:best"]["run_id"] == "v3-pilot-fixed-s7917"
    final = dict(plan, split="final")
    with pytest.raises(SystemExit, match="only for a validation plan"):
        R.resolve_slots(final, R.needed_slots(jobs), {}, str(pilot))
    _, pending = R.resolve_slots(plan, R.needed_slots(jobs), {})
    assert len(pending["pending"]) == 18


# ---------------------------------------------------------------- coverage

def complete_rows(plan, jobs, slots):
    config = {"matrix_hash": plan["matrix_hash"], "plan_id": plan["plan_id"], "precision": "bf16", "model_assets": ASSETS,
              "checkpoint_slots": {k: {"checkpoint_id": v["checkpoint_id"], "checkpoint_sha256": v["checkpoint_sha256"]} for k, v in slots.items()}}
    rows = []
    for j in jobs:
        s = slots.get(j["slot"]) if j["slot"] else None
        rows.append({**j, "checkpoint_slot": j["slot"], "status": "ok", "exact_match": 1, "run_config_id": "run_config_x.json",
                     "plan_id": plan["plan_id"],
                     "privileged_labels_used": j["method_id"] == "oracle",
                     **({"checkpoint_id": s["checkpoint_id"], "checkpoint_sha256": s["checkpoint_sha256"],
                         "policy_seed": s["policy_seed"], "training_precision": "bf16", "pilot_substitute": False} if s else {})})
    for r in rows:
        del r["slot"]
    return rows, {"run_config_x.json": config}


def test_coverage_passes_complete_and_catches_each_gap(world):
    plan, jobs, idx, _, _ = world
    slots, _ = R.resolve_slots(plan, R.needed_slots(jobs), idx)
    rows, configs = complete_rows(plan, jobs, slots)
    assert not any(R.coverage(plan, jobs, rows, configs).values())
    policy = next(i for i, r in enumerate(rows) if r["method_id"] == "rl")
    cases = {
        "missing": rows[:policy] + rows[policy + 1:],
        "duplicate": rows + [rows[0]],
        "outside_plan": rows + [dict(rows[0], case_id="synp-v3-99999")],
        "wrong_checkpoint": [dict(r, checkpoint_sha256="x") if i == policy else r for i, r in enumerate(rows)],
        "unscored": [dict(r, status="error") if i == 0 else r for i, r in enumerate(rows)],
        "labels_outside_oracle": [dict(r, privileged_labels_used=True) if i == policy else r for i, r in enumerate(rows)],
        "run_not_bf16": rows,
    }
    for name, broken in cases.items():
        cfg = {"run_config_x.json": dict(configs["run_config_x.json"], precision="fp16")} if name == "run_not_bf16" else configs
        assert R.coverage(plan, jobs, broken, cfg)[name] >= 1, name
    assert R.coverage(plan, jobs, cases["missing"], configs)["policy_cells_missing_seeds"] == 1
    final = dict(plan, split="final")
    pilots = [dict(r, pilot_substitute=True) if r.get("checkpoint_slot") else r for r in rows]
    assert R.coverage(final, jobs, pilots, configs)["pilot_in_final"] > 0


def test_runner_rows_feed_the_v3_analysis(world):
    """Rows as the runner writes them (real slots) pass the analysis audit and fill the Holm family and Task U contrast."""
    import t3_v3_analysis as A
    _, _, idx, _, _ = world
    full, fjobs = R.build_plan("validation", 3, ["synthetic_priority", "synthetic_code"])
    slots, _ = R.resolve_slots(full, R.needed_slots(fjobs), idx)
    rows, configs = complete_rows(full, fjobs, slots)
    for i, r in enumerate(rows):
        s = slots.get(r["checkpoint_slot"]) if r["checkpoint_slot"] else None
        r |= {"split": "validation", "position_stratum": ["first", "middle", "last"][i % 3], "exact_match": i % 2}
        if s:
            r |= {"training_setting": s["training_setting"], "training_stage": s["training_stage"]}
    assert not any(R.coverage(full, fjobs, rows, configs).values())
    out = A.analyze(rows, configs, {**A.load_json(A.SPEC), "bootstrap_resamples": 50})
    assert [c["name"].split(":")[0] for c in out["holm_family"]] == ["primary", "learning", "content features"]
    assert len(out["task_u_equivalence"]) == 1 and not out["not_run"]
    labels = {k.split("|")[1] for k in out["main_table"]}
    assert {"untrained:main:shock", "rl:ablation:shock", "rl:control:fixed", "rl:main:episode_random"} <= labels


# ---------------------------------------------------------------- stale bindings (T2 acceptance P1)

@pytest.fixture
def written_plan(tmp_path):
    from t3.common import write_jsonl
    plan, jobs = R.build_plan("validation", 1)
    path = tmp_path / "plan.json"
    R.dump_json(path, plan)
    write_jsonl(R.jobs_path(path), jobs)
    return path


def edited_copy(tmp_path, source, edit):
    d = R.load_json(source)
    edit(d)
    path = tmp_path / Path(source).name
    path.write_text(json.dumps(d), encoding="utf-8")
    return path


@pytest.mark.parametrize("target", ["spec", "decision", "task_decisions"])
@pytest.mark.parametrize("entry", ["preflight", "run", "score", "check"])
def test_every_entry_refuses_a_stale_plan_before_loading_anything(written_plan, tmp_path, monkeypatch, target, entry):
    from types import SimpleNamespace
    import t3.common as C
    if target == "spec":
        monkeypatch.setattr(R, "SPEC", edited_copy(tmp_path, R.SPEC, lambda d: d.update(validation_selected_baseline="sink_recent")))
        monkeypatch.setattr(R, "rel", lambda p, real=R.rel: "artifacts/t3_v3/analysis_spec.json" if Path(p) == R.SPEC else real(p))
        real_load = R.load_json
        monkeypatch.setattr(R, "load_json", lambda p: real_load(R.SPEC if str(p).replace("\\", "/").endswith("artifacts/t3_v3/analysis_spec.json") else p))
    elif target == "decision":
        real_load = R.load_json
        monkeypatch.setattr(R, "load_json", lambda p: {**real_load(p), "decision": "edited"} if Path(p) == R.T2_DECISION else real_load(p))
    else:
        real_load = R.load_json
        monkeypatch.setattr(R, "load_json", lambda p: {**real_load(p), "final_cases": 95}
                            if str(p).replace("\\", "/").endswith("artifacts/t3_tasku/decisions.json") else real_load(p))

    def sentinel(*a, **k):
        raise AssertionError("reached inputs/labels/model loading with a stale plan")
    for name in ("verify_inputs", "scored_inputs", "resolve_slots", "read_set"):
        monkeypatch.setattr(R, name, sentinel)
    monkeypatch.setattr(C, "load_model", sentinel)
    monkeypatch.setattr(C, "load_tokenizer", sentinel)
    args = SimpleNamespace(plan=str(written_plan), index=None, pilot_index=None, checkpoint_root=None, output=str(tmp_path / "o"),
                           run_id=None, shard=None, limit=None, retries=0, log_every=1, allow_final=False,
                           results=[str(tmp_path / "r.jsonl")], scored=[str(tmp_path / "s.jsonl")], run_configs=[str(tmp_path)])
    with pytest.raises(SystemExit, match="Stale plan"):
        {"preflight": R.cmd_preflight, "run": R.cmd_run, "score": R.cmd_score, "check": R.cmd_check}[entry](args)


def test_fresh_plan_passes_the_binding_check(written_plan):
    plan, jobs = R.load_plan(written_plan)
    assert plan["analysis_spec"]["canonical"] and plan["t2_decision"]["canonical"] and len(jobs) == plan["jobs"]


# ---------------------------------------------------------------- T1 acceptance: plan identity (P1) and model assets (P2)

def changed_prior_loader(monkeypatch):
    real = R.load_json

    def load(p):
        d = real(p)
        if str(p).replace("\\", "/").endswith("artifacts/t3_taskp/position_prior.json"):
            d = dict(d, scores=[x * 0.5 for x in d["scores"]])
            d["scores_hash"] = R.obj_hash(d["scores"])
        return d
    monkeypatch.setattr(R, "load_json", load)


def test_changed_prior_gives_a_new_identity_and_old_rows_are_rejected(world, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from t3.common import write_jsonl
    import t3.common as C
    old, jobs, idx, _, _ = world
    slots, _ = R.resolve_slots(old, R.needed_slots(jobs), idx)
    rows, configs = complete_rows(old, jobs, slots)
    changed_prior_loader(monkeypatch)
    new, new_jobs = R.build_plan("validation", 1, ["synthetic_priority"])
    assert new["matrix_hash"] == old["matrix_hash"] and new["plan_id"] != old["plan_id"]
    fails = R.coverage(new, new_jobs, rows, configs)
    assert fails["stale_plan_rows"] == len(rows) and fails["missing"] == len(new_jobs)
    # score refuses the old rows under the new plan
    plan_path = tmp_path / "new.json"
    R.dump_json(plan_path, new)
    write_jsonl(R.jobs_path(plan_path), new_jobs)
    write_jsonl(tmp_path / "old.jsonl", rows)
    monkeypatch.setattr(R, "read_set", lambda entry, kind="inputs": [])
    with pytest.raises(SystemExit):
        R.cmd_score(SimpleNamespace(plan=str(plan_path), results=[str(tmp_path / "old.jsonl")], output=str(tmp_path / "s.jsonl")))
    # resume into a folder holding the old plan's rows stops before the model is touched
    out = tmp_path / "run"
    out.mkdir()
    write_jsonl(out / "results.jsonl", rows)

    def sentinel(*a, **k):
        raise AssertionError("model or tokenizer loaded for a stale resume")
    monkeypatch.setattr(R, "verify_inputs", lambda plan, jobs: {})
    monkeypatch.setattr(R, "scored_inputs", lambda plan, jobs: {})
    monkeypatch.setattr(R, "resolve_slots", lambda *a, **k: ({}, {"pending": []}))
    monkeypatch.setattr(C, "load_model", sentinel)
    monkeypatch.setattr(C, "load_tokenizer", sentinel)
    monkeypatch.setattr(R, "local_model_assets", sentinel)
    args = SimpleNamespace(plan=str(plan_path), index=None, pilot_index=None, checkpoint_root=None, output=str(out), run_id=None,
                           shard=None, limit=None, retries=0, log_every=1, allow_final=False)
    with pytest.raises(SystemExit, match="another plan identity"):
        R.cmd_run(args)


def test_edited_plan_identity_is_refused(written_plan):
    plan = R.load_json(written_plan)
    plan["tasks"]["synthetic_priority"]["prior"]["scores_hash"] = "sha256:edited"
    R.dump_json(written_plan, plan)
    with pytest.raises(SystemExit, match="Plan identity"):
        R.load_plan(written_plan)


def test_wrong_local_model_assets_are_refused_before_loading(written_plan, tmp_path, monkeypatch):
    from types import SimpleNamespace
    import t3.common as C
    fake = tmp_path / "other_snapshot"
    fake.mkdir()
    for name in ASSETS["verified_weights"]:
        (fake / name).write_bytes(b"a different but valid-looking snapshot")
    for name in ASSETS["json_files"]:
        (fake / name).write_text("{}", encoding="utf-8")
    monkeypatch.setenv("R1_MODEL_DIR", str(fake))
    with pytest.raises(SystemExit, match="not the pinned model"):
        R.local_model_assets()
    # same weights but a different config/tokenizer file is also a different model
    edited = dict(ASSETS, json_files=dict(ASSETS["json_files"], **{"config.json": "0" * 64}))
    monkeypatch.setattr(R, "local_model_assets", lambda: edited)

    def sentinel(*a, **k):
        raise AssertionError("model or tokenizer loaded from unverified assets")
    monkeypatch.setattr(R, "verify_inputs", lambda plan, jobs: {})
    monkeypatch.setattr(R, "scored_inputs", lambda plan, jobs: {})
    monkeypatch.setattr(R, "resolve_slots", lambda *a, **k: ({}, {"pending": []}))
    monkeypatch.setattr(C, "load_model", sentinel)
    monkeypatch.setattr(C, "load_tokenizer", sentinel)
    args = SimpleNamespace(plan=str(written_plan), index=None, pilot_index=None, checkpoint_root=None, output=str(tmp_path / "o"),
                           run_id=None, shard=None, limit=None, retries=0, log_every=1, allow_final=False)
    for cmd in (R.cmd_run, R.cmd_preflight):
        with pytest.raises(SystemExit, match="model assets differ"):
            cmd(args)


def test_checkpoints_trained_on_other_assets_and_rows_from_other_assets_are_refused(world):
    plan, jobs, idx, payloads, _ = world
    main = json.loads(Path(idx["main"]).read_text(encoding="utf-8"))
    best = str(Path(main["checkpoints"][0]["checkpoint_path"]).resolve())
    other = dict(ASSETS, json_files=dict(ASSETS["json_files"], **{"tokenizer.json": "1" * 64}))
    good = copy.deepcopy(payloads[best])
    payloads[best]["backend"]["verified_model_assets"] = other
    with pytest.raises(SystemExit):
        R.resolve_slots(plan, R.needed_slots(jobs), idx)
    payloads[best] = good
    slots, _ = R.resolve_slots(plan, R.needed_slots(jobs), idx)
    rows, configs = complete_rows(plan, jobs, slots)
    configs["run_config_x.json"]["model_assets"] = other
    assert R.coverage(plan, jobs, rows, configs)["wrong_model_assets"] == len(rows)
