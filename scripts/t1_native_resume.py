"""Verify a real completed native profile resumes without changing any file."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from r1_common import ROOT
from t1.queue import file_hash,write_atomic

ap=argparse.ArgumentParser();ap.add_argument("--model-dir",required=True)
ap.add_argument("--queue",default="results/t1_native_profile")
ap.add_argument("--output",default="results/t1_native_resume.json")
args=ap.parse_args();queue=ROOT/args.queue
def snapshot():return {p.relative_to(queue).as_posix():file_hash(p) for p in sorted(queue.rglob("*")) if p.is_file()}
before=snapshot()
result=subprocess.run([sys.executable,"scripts/t1_native.py","profile","--output",args.queue,"--model-dir",args.model_dir,"--resume"],cwd=ROOT,capture_output=True,text=True,encoding="utf-8")
after=snapshot()
report={"pass":result.returncode==0 and before==after,"returncode":result.returncode,
        "files_unchanged":before==after,"files_checked":len(before),"stdout":result.stdout,"stderr":result.stderr}
write_atomic(ROOT/args.output,report)
print(json.dumps({k:v for k,v in report.items() if k not in ["stdout","stderr"]}))
assert report["pass"]
