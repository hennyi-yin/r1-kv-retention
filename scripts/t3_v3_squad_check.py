"""SQuAD full-cache and closed-book recheck on the current integrated runtime (v3 step 3, validation only).

Reruns the 48 frozen SQuAD validation questions with full context and their closed-book controls in CUDA BF16
with the current ``t3.runtime``, scores them with the frozen scorer, and compares every prediction with the
M2 reference run (``artifacts/t3_m2/results/reference_scored.jsonl.gz``). The final split is never read.

    python scripts/t3_v3_squad_check.py [--output artifacts/t3_v3/evidence/squad_recheck.json]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from t3.common import MODEL_REVISION, ROOT, dump_json, git_state, load_json, load_tokenizer, read_jsonl, source_hashes  # noqa: E402
from t3.data import validate_pair  # noqa: E402
from t3.scoring import score  # noqa: E402

M2 = ROOT / "artifacts" / "t3_m2"
SETS = [("qa-v1-qwen3-nonthinking-answercue", "full_cache"),
        ("qa-closedbook-v1-qwen3-nonthinking-answercue", "closed_book")]
FULL_CACHE_GATE = 0.60  # pre-registered SQuAD answerability gate (artifacts/t3_m2/prompt_selection.json)


def summarize(rows):
    n = len(rows)
    return {"n": n, "exact_match": sum(r["exact_match"] for r in rows) / n,
            "token_f1": sum(r["token_f1"] for r in rows) / n, "format_ok": sum(r["format_ok"] for r in rows) / n}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", default=str(ROOT / "artifacts" / "t3_v3" / "evidence" / "squad_recheck.json"))
    args = ap.parse_args()
    import torch
    from t3.common import load_model
    from t3.runtime import run_episode
    tok = load_tokenizer()
    model = load_model(precision="bf16")
    dtype = str(next(model.parameters()).dtype).removeprefix("torch.")
    if dtype != "bfloat16":
        raise SystemExit(f"Recheck must run in BF16, model is {dtype}")
    reference = {(r["case_id"], r["prompt_version"]): r for r in read_jsonl(M2 / "results" / "reference_scored.jsonl.gz")}
    rows, sets = [], {}
    for pv, method in SETS:
        folder = M2 / "data" / "validation" / pv
        cases = read_jsonl(folder / "inputs.jsonl.gz")
        labels = {l["case_id"]: l for l in read_jsonl(folder / "labels.jsonl.gz")}
        if any(c["split"] != "validation" for c in cases):
            raise SystemExit("Validation only")
        out = []
        for case in cases:
            label = labels[case["case_id"]]
            if method == "full_cache":
                validate_pair(case, label)
            with torch.no_grad():
                row = run_episode(model, tok, case, "unconstrained", method)
            ref = reference[(case["case_id"], pv)]
            s = score(case["task_id"], row["prediction_raw"], label["gold_aliases"])
            out.append({"case_id": case["case_id"], "prompt_version": pv, "method": method, "article_id": label["article_id"],
                        "prediction": row["prediction_raw"], "m2_prediction": ref["prediction_raw"],
                        "same_as_m2": row["prediction_raw"] == ref["prediction_raw"],
                        "same_tokens_as_m2": row["generated_token_ids"] == ref["generated_token_ids"],
                        "m2_exact_match": ref["exact_match"], **{k: s[k] for k in ("exact_match", "token_f1", "format_ok")}})
            print(json.dumps(out[-1]), flush=True)
        m2 = [{"exact_match": r["m2_exact_match"], "token_f1": reference[(r["case_id"], pv)]["token_f1"],
               "format_ok": reference[(r["case_id"], pv)]["format_ok"]} for r in out]
        sets[pv] = {"method": method, "now": summarize(out), "m2": summarize(m2),
                    "predictions_identical_to_m2": sum(r["same_as_m2"] for r in out),
                    "changed": [{k: r[k] for k in ("case_id", "prediction", "m2_prediction", "exact_match", "m2_exact_match")}
                                for r in out if not r["same_as_m2"]]}
        rows += out
    full, closed = sets[SETS[0][0]]["now"], sets[SETS[1][0]]["now"]
    checks = {"full_cache_gate": full["exact_match"] >= FULL_CACHE_GATE,
              "closed_book_below_full_cache": closed["exact_match"] < full["exact_match"],
              "articles": len({r["article_id"] for r in rows if r["method"] == "full_cache"})}
    record = {"schema": "t3-v3-squad-recheck-v1", "split": "validation", "precision": "bf16", "model_dtype": dtype,
              "device": torch.cuda.get_device_name(), "model_revision": MODEL_REVISION,
              "runtime": "t3.runtime.run_episode (current main), question in one forward pass",
              "full_cache_gate": FULL_CACHE_GATE, "checks": checks, "pass": checks["full_cache_gate"] and checks["closed_book_below_full_cache"],
              "sets": sets, "git": git_state(), "sources": source_hashes(), "rows": rows}
    dump_json(args.output, record)
    print(json.dumps({pv: {k: v for k, v in s.items() if k != "changed"} for pv, s in sets.items()}, indent=1))
    print(json.dumps({"checks": checks, "pass": record["pass"]}))
    if not record["pass"]:
        raise SystemExit("SQuAD recheck failed")


if __name__ == "__main__":
    main()
