"""Verify a standalone release, optionally against exact Git object bytes."""
import argparse
import hashlib
import json
import subprocess

from r1_common import ROOT, sha
from t2_policy import load_policy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", default="artifacts/t2_v1")
    ap.add_argument("--git-head", action="store_true")
    args = ap.parse_args()
    release = ROOT/args.release
    manifest = json.loads((release/"file_manifest.json").read_text())
    for relative, digest in manifest["files_sha256"].items():
        if sha(release/relative) != digest:
            raise RuntimeError(f"Release hash mismatch: {relative}")
        if args.git_head:
            path = str((release/relative).relative_to(ROOT)).replace("\\", "/")
            content = subprocess.check_output(["git", "show", "HEAD:"+path], cwd=ROOT)
            if hashlib.sha256(content).hexdigest() != digest:
                raise RuntimeError(f"Git object hash mismatch: {relative}")
    index = json.loads((release/"checkpoint_index.json").read_text())
    for item in index["checkpoints"]:
        model, payload = load_policy(release/item["checkpoint"])
        if payload["config"] != item["config"] or payload["extra"]["updates"] != 256:
            raise RuntimeError("Checkpoint/index mismatch")
    print(json.dumps({"files_checked": len(manifest["files_sha256"]),
                      "policies_loaded": len(index["checkpoints"]), "git_objects_checked": args.git_head,
                      "pass": True}))


if __name__ == "__main__":
    main()
