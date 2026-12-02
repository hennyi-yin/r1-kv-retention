"""Audit and package only freshly generated native T1 evidence."""
import argparse
from collections import defaultdict, Counter
import csv
import gzip
import hashlib
import json
import re
from pathlib import Path
import shutil
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from r1_common import ROOT
from t1.queue import file_hash, write_atomic
from t1.schedules import digest
from t1_native import CONFIG, make_cells, validate_data
from t3.common import read_jsonl, write_jsonl, context_hash
from t3.runtime import case_random_seed
from t3.scoring import score


def gzip_rows(path, rows):
    with gzip.GzipFile(filename=str(path),mode="wb",mtime=0) as file:
        for row in rows: file.write((json.dumps(row,ensure_ascii=False)+"\n").encode())


def audit(folder, tiny=False):
    spec=json.loads((CONFIG/"study.json").read_text(encoding="utf-8"))
    cases=read_jsonl(CONFIG/"inputs/cases.jsonl.gz");labels=read_jsonl(CONFIG/"inputs/labels.jsonl.gz")
    by_case,by_label=validate_data(cases,labels)
    cells=make_cells(cases,spec,tiny)
    ledger=json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
    assert set(ledger["cells"])=={digest(c) for c in cells}
    assert ledger["identity"]["ordered_cells_sha256"]==digest(cells)
    prov=ledger["identity"]["provenance"]
    assert prov["spec_sha256"]==digest(spec) and not prov["final_split_open"]
    index_path=ROOT/"results/t1_native_pilots/checkpoint_index.json"
    assert file_hash(index_path)==prov["checkpoint_index_sha256"]
    checkpoints={r["run_id"]:r for r in json.loads(index_path.read_text(encoding="utf-8"))["checkpoints"]}
    for name,sha in prov["source_hashes"].items():assert file_hash(folder/"source"/name)==sha,name
    result=[]
    for cell in cells:
        entry=ledger["cells"][digest(cell)]
        assert entry["status"]=="success" and entry["cell"]==cell
        path=folder/entry["result_file"];assert file_hash(path)==entry["result_sha256"]
        row=json.loads(path.read_text(encoding="utf-8"))
        assert all(row[k]==v for k,v in cell.items())
        c=by_case[(row["case_id"],row["prompt_version"])];label=by_label[(row["case_id"],row["prompt_version"])]
        assert row["split"]=="validation" and row["precision"]=="fp16" and row["status"]=="ok"
        assert row["source_sha256"]==digest(prov["source_hashes"])
        assert row["context_hash"]==context_hash(c["prefix_ids"]) and row["input_sha256"]==digest(c)
        assert row["no_resurrection"] and row["policy_calls_after_prefix"]==row["evictions_after_prefix"]==0
        assert row["resident_tokens_at_query"]==len(row["prefix_kept_positions"])
        assert row["peak_gpu_reserved_bytes"]>=row["peak_gpu_allocated_bytes"]>=row["base_gpu_allocated_bytes"]
        assert row["forward_timing_synchronized"]
        if row["method_id"] not in ["full_cache","closed_book"]:
            assert all(t["resident_tokens_before_append"]<=t["capacity"] and t["resident_tokens_after_append"]<=t["capacity"] for t in row["prefix_trace"])
        if row["method_id"]=="random": assert row["random_case_seed"]==case_random_seed(row["case_id"])
        if row["method_id"]=="rl":
            assert row["checkpoint_role"]=="integration_pilot"
            entry=checkpoints[row["policy_id"]]
            assert all(row[k]==entry[k] for k in ["checkpoint_id","checkpoint_sha256","training_setting","policy_seed"])
        expected=score(c["task_id"],row["prediction_raw"],label["gold_aliases"])
        assert all(row[k]==v for k,v in expected.items())
        result.append(row)
    return result,ledger,{"pass":True,"episodes":len(result),"measured":sum(r["phase"]=="measurement" for r in result),
        "warmup":sum(r["phase"]=="warmup" for r in result),"all_file_source_identity_budget_scorer_checks_pass":True}


def summarize(rows):
    groups=defaultdict(list)
    for row in rows:
        if row["phase"]!="measurement":continue
        groups[(row["task_id"],row["policy_id"],row["schedule_id"])].append(row)
    output=[]
    for (task,pid,schedule),values in sorted(groups.items(),key=lambda kv:str(kv[0])):
        item={"task_id":task,"policy_id":pid,"schedule_id":schedule,"n":len(values),"method_id":values[0]["method_id"],"training_setting":values[0]["training_setting"]}
        for field in ["resident_kv_bytes_at_query","peak_resident_kv_bytes","peak_transient_append_kv_bytes",
                      "base_gpu_allocated_bytes","peak_gpu_allocated_bytes","peak_incremental_gpu_allocated_bytes","peak_gpu_reserved_bytes","resident_tokens_at_query","generated_tokens"]:
            for suffix,fn in [("median",statistics.median),("min",min),("max",max)]:item[field+"_"+suffix]=fn(r[field] for r in values)
        for timer in ["total","policy","compaction","forward_prefix","forward_answer"]:
            for suffix,fn in [("median",statistics.median),("min",min),("max",max)]:item[timer+"_ms_"+suffix]=fn(r["timings_ms"][timer] for r in values)
        output.append(item)
    return output


def figures(summary,out):
    order=["v2-pilot-fixed-s7917","v2-pilot-episode_random-s7917","v2-pilot-shock-s7917","sink_recent","k_norm","random","full_cache"]
    names=["fixed pilot","random-budget pilot","shock pilot","sink + recent","K-norm","random","full cache"]
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    for i,task in enumerate(["synthetic_code","squad_qa"]):
        rows=[next(r for r in summary if r["task_id"]==task and r["policy_id"]==pid and r["schedule_id"]==("early_drop" if pid!="full_cache" else None)) for pid in order]
        base=[0.]*len(rows)
        for timer,label in [("forward_prefix","prefix forward"),("forward_answer","question/answer forward"),("policy","decision + features"),("compaction","physical compaction")]:
            heights=[r[timer+"_ms_median"] for r in rows]
            axes[i,0].bar(names,heights,bottom=base,label=label);base=[a+b for a,b in zip(base,heights)]
        axes[i,0].set_ylim(0,max(base)*1.5);axes[i,0].set_ylabel("Median component time (ms)")
        axes[i,0].set_title(task+": early drop; full cache unconstrained")
        axes[i,0].legend(fontsize=7,loc="upper right")
        x=list(range(len(rows)))
        axes[i,1].bar([n-.2 for n in x],[r["resident_kv_bytes_at_query_median"]/2**20 for r in rows],width=.4,label="prefix KV at question")
        axes[i,1].bar([n+.2 for n in x],[max(r["peak_resident_kv_bytes_median"],r["peak_transient_append_kv_bytes_median"])/2**20 for r in rows],width=.4,label="peak KV incl. append")
        axes[i,1].set_xticks(x,names);axes[i,1].set_ylabel("KV storage (MiB)");axes[i,1].legend(fontsize=7)
        axes[i,1].set_title("Model and compaction overlap excluded")
    for ax in axes.flat:ax.tick_params(axis="x",labelrotation=35,labelsize=7)
    fig.suptitle("Fresh native T1/T2/T3 FP16 profile: 3 validation cases/task × 2 repeats\nThree one-seed integration pilots; component medians do not sum to median total",fontsize=11)
    fig.savefig(out/"system_costs.png",dpi=170);fig.savefig(out/"system_costs.pdf");plt.close(fig)


def report(out,stats,summary,interop,pilots,forecast):
    unit_log=(out/"unit_tests.log").read_text(encoding="utf-8")
    passed=int(re.search(r"(\d+) passed",unit_log).group(1))
    skipped=re.search(r"(\d+) skipped",unit_log)
    skipped=int(skipped.group(1)) if skipped else 0
    table=[]
    for task in ["synthetic_code","squad_qa"]:
        selected=[r for r in summary if r["task_id"]==task and r["schedule_id"]=="early_drop"]
        for r in selected:
            table.append(f'| {task} | {r["policy_id"]} | {r["n"]} | {r["total_ms_median"]:.1f} | {r["policy_ms_median"]:.1f} | {r["compaction_ms_median"]:.1f} | {r["resident_kv_bytes_at_query_median"]/2**20:.2f} | {r["peak_incremental_gpu_allocated_bytes_median"]/2**20:.1f} |')
    gate=json.loads((out/"gate/gate.json").read_text(encoding="utf-8"))
    text=f'''# T1 native T2/T3 delivery — December 2, 2026

## Replacement and scope

This is a fresh systems delivery based on the team's `t2-t3-prefix-v2` code and latest T3 validation interface. The old T1 experiment using withdrawn PR #1 checkpoints is superseded. None of its checkpoints, profile records, accuracy results or completion counts is used here. Historical T3 artifacts are preserved, but their old-checkpoint interoperability is not evidence for this release.

Native T1 runs CUDA FP16 with the pinned Qwen3-1.7B revision. The evaluation path is T3's Episode with whole-question feeding, its random case seed and context hash, task-specific scoring, and complete T3 result fields. Native checkpoint precision, history masking and audited matrix loading are supported. Withdrawn checkpoints are rejected by the T1 loader; pilot or incomplete native indices cannot fill the nine-main-policy matrix. Resume rejects changed source/model/precision/checkpoint provenance.

## Completed execution

| Evidence | Completed scope |
|---|---|
| Fresh native T2 pilots | Three regimes, seed 7917, 16 episodes and two updates each: 48 training trajectories and 72 initial/post-training ID-validation executions |
| FP32 semantics / FP16 invariants | Compaction-versus-mask, chunked-versus-full, causality, capacity, no resurrection, query isolation, freeze, external repeated-drop plan |
| Profile queue | {stats['profile']['episodes']} successful episodes: {stats['profile']['measured']} measured and {stats['profile']['warmup']} warm-ups |
| Reference reproduction | {stats['reproduction']['episodes']} successful episodes; all eight measured reference cells match original predictions, retained positions and logical KV memory |
| T1 versus direct T3 | {len(interop['t1_t3_pairs'])} real paired runs; prediction, retained positions, random seed, context hash and generated token IDs agree |
| Native T2 versus T3 | {len(interop['native_t2_t3_pairs'])} real paired runs over three native cases and all three pilots; prefix positions agree; predictions agree in {interop['native_prediction_matches']}/{len(interop['native_t2_t3_pairs'])} pairs |

All profile/reproduction rows passed per-file hashes, archived-source checks, input and checkpoint identities, strict scorer replay, capacity and prefix-freeze checks. The completed real queue resumes without changing any result or attempt. Published pilot weights load with the native loader and their original hashes; they are labeled **integration pilots**, not nine completed main policies.

The T3 auditor also accepts all 189/189 explicitly expected validation-matrix rows from measurement repetition zero, with no missing, duplicate, unexpected or invariant-failing rows. Those rows are a subset of the profile, not additional episodes. The matrix declares three integration pilots and never substitutes them into the official nine-main-policy matrix.

The CPU suite passes {passed} tests with {skipped} skips. Two inherited tests that generate final cases are deliberately deselected, keeping this delivery validation-only. Tokenizer replay uses the local snapshot, and the validation QA-builder check uses a SHA-256-verified official SQuAD dev source. Fixture rollouts/checkpoints used by unit tests are not counted as model experiments.

### Precision and query layout

FP32 compacted/masked max JS is {gate['comparisons']['compact_vs_mask']['max_js']:.3g}, with argmax agreement {gate['comparisons']['compact_vs_mask']['argmax_agreement']:.2f}. Numerical thresholds were max JS < 0.001 and argmax agreement ≥ 0.95. Episode checks use actual FP16. This verifies tested cache semantics without promising bit-identical low-precision logits across attention shapes.

T2's canonical training runtime still feeds questions in 32-token pieces. T3 evaluation feeds the whole question, as selected by its validation protocol. Prefix decisions must agree; the prediction-agreement diagnostic above reports the actual outcome rather than silently equating these arithmetic paths. The checkpoint metadata and fresh source hashes identify the exact training/evaluation implementations.

## System measurements

The profile uses three published synthetic validation cases, three QA cases from distinct validation articles, and three matching closed-book controls. There are two repetitions, five constrained schedules, three one-seed native pilots and sink-plus-recent/K-norm/random baselines; full-cache and closed-book references are outside the constrained ranking. These are descriptive systems measurements on already-used validation data, not independent final accuracy or proof of RL superiority.

Early-drop medians (six executions per method/task):

| Task | Policy / method | n | Total ms | Decision + features ms | Compaction ms | Prefix KV MiB | Incremental allocation peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(table)}

![Native system costs](../artifacts/t1_native_v2/system_costs.png)

Full reference, closed-book, per-schedule ranges, forward splits and absolute/reserved allocation are in the [cost table](../artifacts/t1_native_v2/system_costs.csv). All three controllers remain resident for every profile method. Warm-ups are excluded. Cleanup/cache release is outside the timer; forward, selection/features and compaction timings synchronize CUDA. Total includes host runtime/diagnostic overhead and excludes task scoring, serialization, model load and cleanup. Pure MLP inference is not isolated. Component medians need not sum to median total, and this is not service p95/p99.

At 1024 tokens the nominal early/late budgets both equal 458,752. Final retained prefix occupancy differs under irreversible deletion (typically 512/384); actual occupancy is recorded. Prefix KV excludes model and temporary compaction overlap. Resident peaks include query/answer KV; append peaks track temporary prefix writes. PyTorch allocation peaks include model/controllers, masks/features/logits/forward and old/new compaction workspace. Reserved bytes are allocator reservations, and driver/context/other-process memory is excluded. The prefix cap is not a total-GPU hard limit.

## Project handoff and remaining work

The native training matrix still has **0/9 main policies**. These three integration pilots do not change that count or complete T2.4/T2.5. The measured final-matrix forecast is {forecast['estimated_episode_hours']:.2f} episode-hours for the published 11,808-job layout on this workload/hardware, before loading, orchestration, retries and warm-up; RL cost is estimated from the small pilots. The 8192-episode training allocation remains a separate resource decision.

T3 has now supplied natural-text validation data and the formal matrix tools; the earlier statement that those implementations were absent is superseded. Native loaders/precision/index support are integrated here. Formal final execution still waits for nine genuinely completed native main checkpoints and a newly recorded source/precision gate. No final inputs/labels were materialized or scored by this delivery, and no frozen final sample counts/prompts were changed. Native FP16 results cannot be pooled with T3's historical BF16 measurements.

T1.1–T1.4 and T1.6–T1.7 are complete for this release. T1.5's integration pilot and measured scheduling estimates are complete; execution/audit of the official nine-policy final matrix remains explicitly pending those checkpoints. This report does not certify full-project M3 completion.

## Reproduction

See [the protocol](T1_NATIVE_PROTOCOL.md) and `configs/t1_native_v2/study.json` for predeclared inputs, warm-ups and schedules. Commands use a fresh directory and the pinned model snapshot:

```powershell
python -m pip install -r requirements-dev.txt
$env:R1_MODEL_DIR = 'C:/path/to/pinned/Qwen3-1.7B'
$env:R1_TOKENIZER_DIR = $env:R1_MODEL_DIR
New-Item -ItemType Directory -Force results | Out-Null
python -m pytest -q -k 'not test_splits_disjoint and not test_synthetic_prompt_replay_and_span' *> results/t1_native_unit.log
python scripts/t1_native.py gate --output results/t1_native_gate_v3
python scripts/t1_native.py pilots --output results/t1_native_pilots
python scripts/t1_native.py profile --output results/t1_native_profile
python scripts/t1_native.py profile --output results/t1_native_profile --resume
python scripts/t1_native_resume.py --model-dir $env:R1_MODEL_DIR
python scripts/t1_native.py interop --output results/t1_native_interop
python scripts/t1_native.py reproduce --output results/t1_native_reproduction
python scripts/t1_native_report.py build --output results/t1_native_regenerated
python scripts/t1_native_report.py verify --output results/t1_native_regenerated
python scripts/t1_native_report.py verify
```

For the optional raw QA-builder unit test, place official SQuAD v1.1 dev at `data/raw/squad-dev-v1.1.json` with SHA-256 `95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9`. Without it, that one test is skipped; profiling uses committed validation inputs and does not need the raw dataset. No final case builders should be run for this validation-only reproduction.

The portable [native artifact](../artifacts/t1_native_v2/) contains fresh raw records/manifests, validation inputs/labels, source snapshots, three native pilot checkpoints and complete pilot logs/banks, correctness/interoperability/resume/reproduction evidence, measurements and a SHA-256 inventory. Model weights are not redistributed. Gate/queue provenance binds source, model assets, precision, checkpoint hashes and hardware/software versions. Recompute a new gate after changing core source; never relabel old results or bypass the main-matrix guard.
'''
    (ROOT/"docs/T1_NATIVE_REPORT.md").write_text(text,encoding="utf-8")


def build(out):
    out.mkdir(parents=True,exist_ok=False)
    stats={};bundles={}
    for name,tiny in [("profile",False),("reproduction",True)]:
        root=ROOT/('results/t1_native_'+name)
        rows,ledger,checks=audit(root,tiny)
        folder=out/name;folder.mkdir()
        gzip_rows(folder/"records.jsonl.gz",rows);gzip_rows(folder/"manifest.jsonl.gz",[ledger]);write_atomic(folder/"audit.json",checks)
        stats[name]=checks;bundles[name]=(rows,ledger)
    shutil.copytree(ROOT/"results/t1_native_profile/source",out/"source")
    shutil.copytree(ROOT/"results/t1_native_gate_v3",out/"gate")
    shutil.copytree(CONFIG,out/"config")
    shutil.copyfile(ROOT/"results/t1_native_unit.log",out/"unit_tests.log")
    interop=json.loads((ROOT/"results/t1_native_interop/check.json").read_text(encoding="utf-8"));assert interop["pass"]
    write_atomic(out/"interop.json",interop)
    resume=json.loads((ROOT/"results/t1_native_resume.json").read_text(encoding="utf-8"));assert resume["pass"]
    write_atomic(out/"resume_check.json",resume)
    pilot_root=ROOT/"results/t1_native_pilots";pilot_index=json.loads((pilot_root/"checkpoint_index.json").read_text(encoding="utf-8"))
    destination=out/"pilots";destination.mkdir();write_atomic(destination/"checkpoint_index.json",pilot_index)
    shutil.copyfile(pilot_root/"provenance.json",destination/"provenance.json")
    for entry in pilot_index["checkpoints"]:
        path=pilot_root/entry["checkpoint_path"];assert file_hash(path)==entry["checkpoint_sha256"]
        dest=destination/entry["run_id"];dest.mkdir()
        for name in ["best.pt","config.json","integrity.json","manifest.json","learning.jsonl","validation.jsonl"]:shutil.copyfile(path.parent/name,dest/name)
        for name in ["episodes.jsonl","case_bank.json"]:
            with gzip.GzipFile(filename=str(dest/(name+".gz")),mode="wb",mtime=0) as file:file.write((path.parent/name).read_bytes())
        integrity=json.loads((dest/"integrity.json").read_text(encoding="utf-8"));assert integrity["pass"] and integrity["train_episodes"]==16
    rows=bundles["profile"][0]
    reference={(r["case_id"],r["prompt_version"],r["policy_id"],r["schedule_id"],r["repeat"]):r for r in rows if r["phase"]=="measurement"}
    checks=[]
    for row in bundles["reproduction"][0]:
        if row["phase"]!="measurement":continue
        original=reference[(row["case_id"],row["prompt_version"],row["policy_id"],row["schedule_id"],row["repeat"])]
        matches={f:row[f]==original[f] for f in ["prediction_raw","prefix_kept_positions","generated_token_ids","resident_kv_bytes_at_query","peak_resident_kv_bytes","peak_transient_append_kv_bytes","context_hash","input_sha256","exact_match"]}
        assert all(matches.values()),matches
        checks.append({"case_id":row["case_id"],"policy_id":row["policy_id"],"schedule_id":row["schedule_id"],"matches":matches})
    write_atomic(out/"reproduction_check.json",{"pass":True,"comparisons":checks,"timing_and_allocator_peaks_may_vary":True})
    summary=summarize(rows);write_atomic(out/"system_costs.json",summary)
    from t3.analysis import audit as t3_audit
    validation_rows=[r for r in rows if r["phase"]=="measurement" and r["repeat"]==0]
    validation_cases=read_jsonl(CONFIG/"inputs/cases.jsonl.gz")
    pilot_slots={e["run_id"]:e for e in pilot_index["checkpoints"]}
    validation_jobs=[{k:r[k] for k in ["case_id","prompt_version","method_id","schedule_id"]}|
        {"checkpoint":r["policy_id"] if r["method_id"]=="rl" else None} for r in
        make_cells(validation_cases,json.loads((CONFIG/"study.json").read_text(encoding="utf-8"))) if r["phase"]=="measurement" and r["repeat"]==0]
    handoff=t3_audit(validation_rows,["rl","sink_recent","k_norm","random","full_cache","closed_book"],
        ["fixed_256","fixed_448","fixed_512","early_drop","late_drop"],validation_cases,validation_jobs,pilot_slots)
    assert handoff["pass"],handoff
    write_atomic(out/"t3_validation_handoff_audit.json",handoff)
    write_atomic(out/"t3_validation_handoff_matrix.json",{"scope":"T1 integration pilots, validation only; not final main matrix","jobs":validation_jobs,"slots":pilot_slots})
    write_jsonl(out/"t3_validation_handoff_rows.jsonl.gz",validation_rows)
    with (out/"system_costs.csv").open("w",encoding="utf-8",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
    figures(summary,out)
    times=defaultdict(list)
    for row in rows:
        if row["phase"]=="measurement":times[(row["task_id"],row["method_id"])].append(row["timings_ms"]["total"]/1000)
    forecast=[]
    for task in ["synthetic_code","squad_qa"]:
        for method,count in [("rl",4320),("sink_recent",480),("k_norm",480),("random",480),("full_cache",96)]:
            forecast.append({"task":task,"method":method,"jobs":count,"mean_episode_s":statistics.mean(times[(task,method)])})
    forecast.append({"task":"squad_qa","method":"closed_book","jobs":96,"mean_episode_s":statistics.mean(times[("squad_qa","closed_book")])})
    forecast={"rows":forecast,"jobs":sum(r["jobs"] for r in forecast),"estimated_episode_hours":sum(r["jobs"]*r["mean_episode_s"] for r in forecast)/3600,"scope":"provisional pilot-cost extrapolation; excludes loading, bookkeeping, retries, warm-up"}
    write_atomic(out/"final_queue_forecast.json",forecast)
    write_atomic(out/"summary.json",stats)
    (out/"tools").mkdir()
    for name in ["t1_native.py","t1_native_report.py","t1_native_resume.py"]:shutil.copyfile(ROOT/"scripts"/name,out/"tools"/name)
    report(out,stats,summary,interop,pilot_index,forecast)
    write_atomic(out/"artifact_hashes.json",{p.relative_to(out).as_posix():file_hash(p) for p in sorted(out.rglob("*")) if p.is_file()})
    print(json.dumps({"pass":True,"queues":stats,"final_forecast_hours":forecast["estimated_episode_hours"]}))


def verify(out):
    hashes=json.loads((out/"artifact_hashes.json").read_text(encoding="utf-8"))
    for name,sha in hashes.items():assert file_hash(out/name)==sha,name
    count=0
    for name in ["profile","reproduction"]:
        rows=read_jsonl(out/name/"records.jsonl.gz");ledger=read_jsonl(out/name/"manifest.jsonl.gz")[0]
        keys=["case_id","prompt_version","policy_id","method_id","schedule_id","repeat","phase"]
        by_id={digest({k:r[k] for k in keys}):r for r in rows}
        assert len(by_id)==len(ledger["cells"])==len(rows)
        for key,entry in ledger["cells"].items():
            assert entry["status"]=="success"
            assert hashlib.sha256(json.dumps(by_id[key],ensure_ascii=False,indent=2).encode()).hexdigest()==entry["result_sha256"]
        for path,sha in ledger["identity"]["provenance"]["source_hashes"].items():assert file_hash(out/"source"/path)==sha
        count+=len(rows)
    from t1.policies import load_checkpoint
    index=json.loads((out/"pilots/checkpoint_index.json").read_text(encoding="utf-8"))
    assert index["stage"]=="pilot" and all(r["role"]=="integration_pilot" for r in index["checkpoints"])
    for entry in index["checkpoints"]:
        path=out/"pilots"/entry["checkpoint_path"];assert file_hash(path)==entry["checkpoint_sha256"]
        load_checkpoint(path,"fp16","cpu")
    for name in ["reproduction_check.json","resume_check.json","interop.json"]:assert json.loads((out/name).read_text(encoding="utf-8"))["pass"]
    print(json.dumps({"pass":True,"inventory_files":len(hashes),"queue_episodes":count,"native_pilot_checkpoints":len(index["checkpoints"])}))


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("mode",choices=["build","verify"]);ap.add_argument("--output",default="artifacts/t1_native_v2")
    args=ap.parse_args();(build if args.mode=="build" else verify)(ROOT/args.output)
