"""Read-only verification of portable T1 evidence; no GPU needed."""
import argparse
import hashlib
import json
from r1_common import ROOT
from t1.queue import file_hash
from t1.schedules import digest
from t1_run import read_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", default="artifacts/t1_v1")
    args = ap.parse_args()
    root = ROOT/args.release
    hashes = json.loads((root/"release_hashes.json").read_text())
    for name, checksum in hashes.items(): assert file_hash(root/name) == checksum, name
    counts = {}
    for name in ["benchmark", "native", "reproduction"]:
        rows = read_rows(root/name/"records.jsonl.gz")
        ledger = read_rows(root/name/"manifest.jsonl.gz")[0]
        by_cell = {digest({k:r[k] for k in ["case_id", "policy_id", "method_id", "schedule_id", "repeat", "phase"]}): r for r in rows}
        assert len(by_cell) == len(rows) == len(ledger["cells"])
        assert ledger["identity"]["provenance"]["cases_sha256"] == file_hash(root/name/"cases.jsonl")
        assert ledger["identity"]["provenance"]["labels_sha256"] == file_hash(root/name/"labels.jsonl")
        for key, entry in ledger["cells"].items():
            assert entry["status"] == "success"
            serialized = json.dumps(by_cell[key], ensure_ascii=False, indent=2).encode()
            assert hashlib.sha256(serialized).hexdigest() == entry["result_sha256"]
        for path, checksum in ledger["identity"]["provenance"]["source_hashes"].items():
            assert file_hash(root/"source"/path) == checksum, path
        counts[name] = len(rows)
    assert json.loads((root/"reproduction_check.json").read_text())["pass"]
    assert json.loads((root/"gate/gate.json").read_text())["pass"]
    assert json.loads((root/"training_interface_check.json").read_text())["pass"]
    print(json.dumps({"pass": True, "file_hashes": len(hashes), "episodes": counts}))


if __name__ == "__main__": main()
