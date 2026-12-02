"""Run the notebook's actual cells against temporary files and a fake Colab UI.

No GPU/cloud jobs run here. These regressions cover reruns and lost globals.
"""
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import types
import zipfile
from pathlib import Path

import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks/T2_M2_Colab.ipynb"


def cell(index, content):
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return "".join(notebook["cells"][index]["source"]).replace("/content", content.as_posix())


def colab_mock(monkeypatch, payload=None):
    downloads = []
    files = types.SimpleNamespace(upload=lambda: {"source.zip": payload},
                                  download=lambda path: downloads.append(Path(path)))
    module = types.ModuleType("google.colab")
    module.files = files
    monkeypatch.setitem(sys.modules, "google", types.ModuleType("google"))
    monkeypatch.setitem(sys.modules, "google.colab", module)
    return downloads


def source_zip(corrupt=False, traverse=False):
    payload = b"# fixture source\n"
    export = {"base_commit": "fixture", "files_sha256": {
        "scripts/t2_run.py": hashlib.sha256(payload).hexdigest()}}
    result = io.BytesIO()
    with zipfile.ZipFile(result, "w") as archive:
        archive.writestr("r1-kv-retention/scripts/t2_run.py", payload + (b"changed" if corrupt else b""))
        archive.writestr("r1-kv-retention/EXPORT_MANIFEST.json", json.dumps(export))
        if traverse:
            archive.writestr("../outside.txt", "bad")
    return result.getvalue()


def test_repeated_upload_preserves_existing_workspace_and_verifies_source(tmp_path, monkeypatch):
    content = tmp_path / "content"; content.mkdir()
    old = content / "t2_workspace"; old.mkdir()
    (old / "keep.txt").write_text("existing results")
    colab_mock(monkeypatch, source_zip())
    monkeypatch.chdir(tmp_path)
    for key in ["HF_HOME", "R1_DEVICE", "R1_PRECISION"]:
        monkeypatch.setenv(key, "restore-after-test")
    first = {"PRECISION": "fp16"}
    exec(compile(cell(3, content), "upload-cell", "exec"), first)
    second = {"PRECISION": "fp16"}
    exec(compile(cell(3, content), "upload-cell", "exec"), second)
    assert first["workspace"] != second["workspace"]
    assert (first["REPO"] / "scripts/t2_run.py").is_file()
    assert first["SOURCE_ZIP_SHA256"] == second["SOURCE_ZIP_SHA256"]
    assert (old / "keep.txt").read_text() == "existing results"


@pytest.mark.parametrize("corrupt,traverse", [(True, False), (False, True)])
def test_upload_rejects_modified_or_escaping_package(tmp_path, monkeypatch, corrupt, traverse):
    content = tmp_path / "content"; content.mkdir()
    colab_mock(monkeypatch, source_zip(corrupt, traverse))
    with pytest.raises(AssertionError):
        exec(compile(cell(3, content), "upload-cell", "exec"), {"PRECISION": "fp16"})
    assert not (tmp_path / "outside.txt").exists()


def test_repeated_setup_keeps_outputs_and_records_active_run(tmp_path, monkeypatch):
    content = tmp_path / "content"; content.mkdir()
    repo = content / "repo"; repo.mkdir()
    def fake_run(args, **kwargs):
        output = Path(args[args.index("--output") + 1])
        if "prepare" in args:
            output.mkdir()
        else:
            output.write_text("{}")
        return types.SimpleNamespace(returncode=0)
    monkeypatch.setattr(subprocess, "run", fake_run)
    context = {"Path": Path, "tempfile": tempfile, "json": json, "sys": sys,
               "subprocess": subprocess, "REPO": repo, "PRECISION": "fp16",
               "SOURCE_ZIP_SHA256": "fixture"}
    exec(compile(cell(5, content), "setup-cell", "exec"), context)
    first = context["RUN_ROOT"]
    (first / "checkpoint-fixture.txt").write_text("keep")
    exec(compile(cell(5, content), "setup-cell", "exec"), context)
    assert first != context["RUN_ROOT"]
    assert (first / "checkpoint-fixture.txt").read_text() == "keep"
    assert json.loads((content / "t2_active_run.json").read_text())["run_root"] == str(context["RUN_ROOT"])


def saved_run(content):
    root = content / "t2_results/saved"
    (root / "configs").mkdir(parents=True)
    (root / "gate").mkdir()
    (root / "gate/gate.json").write_text("{}")
    repo = content / "t2_workspace/r1-kv-retention"
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts/t2_run.py").write_text("# fixture")
    (content / "t2_active_run.json").write_text(json.dumps({"run_root": str(root), "repo": str(repo), "precision": "fp16"}))
    return root, repo


def test_evaluation_recovers_globals_without_retraining_and_reuses_complete_evaluations(tmp_path, monkeypatch):
    content = tmp_path / "content"; content.mkdir()
    root, _ = saved_run(content)
    downloads = colab_mock(monkeypatch)
    calls = []
    def fake_run(args, **kwargs):
        command = args[6]
        calls.append(command)
        assert command != "train"
        output = Path(args[args.index("--output") + 1])
        if command == "pilot-eval":
            methods = args[args.index("--methods") + 1:]
            checkpoint = args[args.index("--checkpoint") + 1]
            output.mkdir(parents=True)
            summary = {"split": "validation", "checkpoint": checkpoint,
                       "rows": [{"schedule_id": schedule, "method": method, "n": 32, "accuracy": 0.5}
                                for schedule in ["fixed_384", "shock_train", "early_ood", "late_ood"]
                                for method in methods]}
            (output / "summary.json").write_text(json.dumps(summary))
        else:
            assert command == "audit"
            output.write_text("{}")
        return types.SimpleNamespace(returncode=0)
    monkeypatch.setattr(subprocess, "run", fake_run)
    for key in ["HF_HOME", "R1_DEVICE", "R1_PRECISION"]:
        monkeypatch.setenv(key, "restore-after-test")
    context = {"display": lambda value: None}
    exec(compile(cell(11, content), "evaluation-cell", "exec"), context)
    assert context["RUN_ROOT"] == root
    assert calls.count("pilot-eval") == 3 and calls.count("audit") == 1
    assert len(downloads) == 3 and all(p.is_file() for p in downloads)
    exec(compile(cell(11, content), "evaluation-cell", "exec"), {"display": lambda value: None})
    assert calls.count("pilot-eval") == 3 and calls.count("audit") == 2


def test_download_recovers_globals_even_when_source_is_missing(tmp_path, monkeypatch):
    content = tmp_path / "content"; content.mkdir()
    root = content / "saved"; root.mkdir()
    (root / "checkpoint.pt").write_bytes(b"fixture")
    (content / "t2_active_run.json").write_text(json.dumps({"run_root": str(root)}))
    downloads = colab_mock(monkeypatch)
    context = {}
    exec(compile(cell(13, content), "download-cell", "exec"), context)
    assert downloads == []  # Export remains usable when the JavaScript download widget fails.
    with zipfile.ZipFile(context["archive_path"]) as archive:
        assert archive.read("checkpoint.pt") == b"fixture"


def test_evaluation_explains_missing_runtime_files_before_launching_jobs(tmp_path, monkeypatch):
    content = tmp_path / "content"; content.mkdir()
    root, _ = saved_run(content)
    import shutil
    shutil.rmtree(root)
    with pytest.raises(AssertionError, match="实验文件已不存在"):
        exec(compile(cell(11, content), "evaluation-cell", "exec"), {})


def test_completed_gate_is_reused_only_for_identical_source_and_precision(tmp_path, monkeypatch):
    content = tmp_path / "content"; content.mkdir()
    root, repo = saved_run(content)
    revision = "fixture-revision"
    (root / "configs/m2-fixed-s7917.json").write_text(json.dumps({"model_revision": revision}))
    paths = {"runtime_sha256": "scripts/r1_feasibility.py", "common_sha256": "scripts/r1_common.py",
             "eviction_sha256": "scripts/t2/eviction.py", "protocol_sha256": "scripts/t2/protocol.py"}
    gate = {"device": "cuda", "precision": "fp16", "model_revision": revision,
            "episode_seconds": [1], **{k: True for k in ["pass", "position_and_mask_pass",
                "pre_drop_post_append_pass", "decode_cap_pass", "irreversible_recovery_pass"]}}
    for key, relative in paths.items():
        path = repo / relative; path.parent.mkdir(parents=True, exist_ok=True); path.write_text(relative)
        gate[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    (root / "gate/gate.json").write_text(json.dumps(gate))
    def must_not_run(*args, **kwargs):
        raise AssertionError("An identical completed gate should not launch GPU work")
    monkeypatch.setattr(subprocess, "run", must_not_run)
    for key in ["HF_HOME", "R1_DEVICE", "R1_PRECISION"]:
        monkeypatch.setenv(key, "restore-after-test")
    exec(compile(cell(7, content), "gate-cell", "exec"), {})
    (repo / paths["runtime_sha256"]).write_text("changed source")
    with pytest.raises(AssertionError, match="源码或设备"):
        exec(compile(cell(7, content), "gate-cell", "exec"), {})


def test_completed_training_is_not_repeated_and_source_changes_block_reuse(tmp_path, monkeypatch):
    content = tmp_path / "content"; content.mkdir()
    root, repo = saved_run(content)
    runtime_sha = hashlib.sha256((repo / "scripts/t2_run.py").read_bytes()).hexdigest()
    for regime in ["fixed", "episode_random", "shock"]:
        run_id = "m2-" + regime + "-s7917"
        config = {"regime": regime}
        (root / "configs" / (run_id + ".json")).write_text(json.dumps(config))
        folder = root / "runs" / run_id; folder.mkdir(parents=True)
        (folder / "config.json").write_text(json.dumps(config))
        (folder / "manifest.json").write_text(json.dumps({"status": "complete", "source": {
            "source_sha256": {"scripts/t2_run.py": runtime_sha}}}))
        (folder / "integrity.json").write_text('{"pass":true}')
        for name in ["best.pt", "final.pt"]: (folder / name).write_bytes(b"fixture")
    calls = []
    def only_audit(args, **kwargs):
        calls.append(args[6])
        assert args[6] == "audit", "Completed training must not run again"
        return types.SimpleNamespace(returncode=0)
    monkeypatch.setattr(subprocess, "run", only_audit)
    downloads = colab_mock(monkeypatch)
    for key in ["HF_HOME", "R1_DEVICE", "R1_PRECISION"]:
        monkeypatch.setenv(key, "restore-after-test")
    exec(compile(cell(9, content), "train-cell", "exec"), {})
    assert calls == ["audit"] and len(downloads) == 3
    def unavailable_widget(path):
        raise RuntimeError("Colab output JavaScript unavailable")
    sys.modules["google.colab"].files.download = unavailable_widget
    exec(compile(cell(9, content), "train-cell", "exec"), {})
    assert calls == ["audit", "audit"]  # UI export failures must not stop the job matrix.
    (repo / "scripts/t2_run.py").write_text("changed")
    with pytest.raises(AssertionError, match="源码版本"):
        exec(compile(cell(9, content), "train-cell", "exec"), {})
