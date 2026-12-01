"""Verify that a real completed CUDA queue resumes without new attempts."""
import argparse
import json
import subprocess
import sys
from r1_common import ROOT
from t1.queue import file_hash, write_atomic


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--queue", default="results/t1_benchmark_v1")
    ap.add_argument("--gate", default="results/t1_gate_v2/gate.json")
    ap.add_argument("--output", default="results/t1_resume_check_v1.json")
    args = ap.parse_args()
    queue = ROOT/args.queue
    def snapshot(): return {str(p.relative_to(queue)): file_hash(p) for p in queue.rglob("*") if p.is_file()}
    before = snapshot()
    result = subprocess.run([sys.executable, "scripts/t1_run.py", "execute", "--output", args.queue,
                             "--gate", args.gate, "--model-dir", args.model_dir, "--resume"],
                            cwd=ROOT, capture_output=True, text=True)
    after = snapshot()
    report = {"pass": result.returncode == 0 and before == after,
              "returncode": result.returncode, "queue_files_unchanged": before == after,
              "files_checked": len(before), "stdout": result.stdout, "stderr": result.stderr}
    write_atomic(ROOT/args.output, report)
    print(json.dumps({k:v for k,v in report.items() if k not in ["stdout", "stderr"]}))
    assert report["pass"]


if __name__ == "__main__": main()
