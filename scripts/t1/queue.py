"""Atomic per-cell execution ledger; output hashes are checked before reuse."""
import json
import os
from pathlib import Path
import time

from .schedules import digest


def write_atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(value, file, ensure_ascii=False, indent=2)
        file.flush()
        os.fsync(file.fileno())
    os.replace(tmp, path)


def file_hash(path):
    import hashlib
    h = hashlib.sha256()
    with Path(path).open("rb") as file:
        for data in iter(lambda: file.read(8*1024*1024), b""):
            h.update(data)
    return h.hexdigest()


def cell_id(cell):
    return digest(cell)


def execute(output, cells, provenance, callback, resume=False):
    """One process per output root. Callback exceptions remain failed cells."""
    output = Path(output)
    # Exclusive lock prevents concurrent workers from corrupting one ledger.
    output.mkdir(parents=True, exist_ok=True)
    lock = output/"queue.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as error:
        raise RuntimeError("Queue locked; verify the process stopped before removing a stale lock") from error
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    try:
        path = output/"manifest.json"
        ids = [cell_id(c) for c in cells]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate cells in job matrix")
        identity = {"provenance": provenance, "ordered_cells_sha256": digest(cells)}
        if path.exists():
            if not resume:
                raise ValueError("Output already exists; use --resume for identical configurations")
            ledger = json.loads(path.read_text(encoding="utf-8"))
            if ledger["identity"] != identity:
                raise ValueError("Source, data, checkpoint or configuration changed; use a new output")
        else:
            if any(p.name != "queue.lock" for p in output.iterdir()):
                raise ValueError("Fresh output root required")
            ledger = {"schema": "t1-queue-v1", "identity": identity,
                      "cells": {key: {"cell": cell, "status": "pending", "attempts": []}
                                for key, cell in zip(ids, cells)}}
        write_atomic(path, ledger)
        for key in ids:
            entry = ledger["cells"][key]
            if entry["status"] == "success":
                result = output/entry["result_file"]
                if not result.is_file() or file_hash(result) != entry["result_sha256"]:
                    raise RuntimeError("Completed result changed or went missing")
                continue
            attempt = len(entry["attempts"])
            entry["status"] = "running"
            entry["attempts"].append({"index": attempt, "started_unix": time.time(), "status": "running"})
            write_atomic(path, ledger)
            try:
                result = callback(entry["cell"])
                relative = f"cells/{key}/attempt_{attempt:03d}.json"
                write_atomic(output/relative, result)
                entry.update(status="success", result_file=relative, result_sha256=file_hash(output/relative))
                entry["attempts"][-1].update(status="success", finished_unix=time.time())
            except Exception as error:
                entry["status"] = "failed"
                entry["attempts"][-1].update(status="failed", error_type=type(error).__name__, error=str(error), finished_unix=time.time())
            write_atomic(path, ledger)
        result = {"expected": len(cells), "success": sum(e["status"] == "success" for e in ledger["cells"].values()),
                  "failed": sum(e["status"] == "failed" for e in ledger["cells"].values())}
        result["pass"] = result["success"] == result["expected"]
        write_atomic(output/"completion.json", result)
        return ledger, result
    finally:
        lock.unlink(missing_ok=True)
