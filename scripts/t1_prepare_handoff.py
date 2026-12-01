"""Prepare independent T3-contract inputs and a small reference rerun."""
import argparse
import copy
import json
from pathlib import Path
from transformers import AutoTokenizer
from r1_common import ROOT
from t1.queue import write_atomic
from t2v2.tasks import synthetic, validate_pair


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    args = ap.parse_args()
    original = ROOT/"configs/t1/benchmark"
    spec = json.loads((original/"spec.json").read_text())
    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    destination = ROOT/"configs/t1/native_validation"
    destination.mkdir(parents=True, exist_ok=False)
    pairs = [synthetic(tok, "validation", i, cue=True) for i in [3, 4, 5]]
    for case, label in pairs: validate_pair(case, label)
    for index, name in enumerate(["cases", "labels"]):
        with (destination/f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") as file:
            for pair in pairs: file.write(json.dumps(pair[index])+"\n")
    native = copy.deepcopy(spec)
    native.update(dataset_id="t3-prefix-v2-native-validation-integration-three-cases",
                  cases="configs/t1/native_validation/cases.jsonl", labels="configs/t1/native_validation/labels.jsonl",
                  policy_ids=["shock_seed7917", "sink_recent", "k_norm", "random", "full_cache"],
                  schedules=["early_drop", "late_drop"], repeats=1)
    write_atomic(destination/"spec.json", native)
    repro = copy.deepcopy(spec)
    destination = ROOT/"configs/t1/reproduction"
    destination.mkdir(parents=True, exist_ok=False)
    for name in ["cases", "labels"]:
        first = (original/f"{name}.jsonl").read_text().splitlines()[0]
        (destination/f"{name}.jsonl").write_text(first+"\n", encoding="utf-8")
    repro.update(cases="configs/t1/reproduction/cases.jsonl", labels="configs/t1/reproduction/labels.jsonl",
                 policy_ids=["shock_seed7917", "sink_recent"], schedules=["early_drop", "late_drop"], repeats=1)
    write_atomic(destination/"spec.json", repro)
    print(json.dumps({"native_cases": len(pairs), "reproduction_cases": 1, "final_split_opened": False}))


if __name__ == "__main__": main()
