"""Execute development diagnostics after the three v2 pilots, never final data."""
import argparse
import json
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"scripts"))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    args=parser.parse_args()
    from t2v2_run import diagnose
    from t2v2.backend import Backend
    from t2v2.tasks import synthetic,score
    from t2v2.training import write
    gate=args.root/"gate/gate.json"
    checkpoint=args.root/"runs/v2-pilot-shock-s7917/best.pt"
    out=args.root/"diagnostics"
    if not out.exists():diagnose(checkpoint,gate,out,3,["early_drop","late_drop"])
    probe=args.root/"prompt_probe"
    probe.mkdir(exist_ok=False)
    backend=Backend(gate)
    rows=[]
    for cue in [False,True]:
        for index in range(3):
            case,label=synthetic(backend.tokenizer,"validation",index,cue=cue)
            for method in ["full_cache","sink_recent"]:
                row,_,_=backend.run(case,"fixed_448",method)
                raw=row["prediction_raw"]
                found=re.findall(r"\b[0-9]{4}\b",raw)
                row.update(cue=cue,prompt_version=case["prompt_version"],
                    strict_em=score(raw,label["gold_aliases"]),
                    extracted_code_em=float(bool(found) and found[0] in label["gold_aliases"]),
                    format_failure=not bool(re.fullmatch(r"[0-9]{4}",raw.strip())))
                rows.append(row)
                print(json.dumps({"cue":cue,"case":case["case_id"],"method":method,"raw":raw,"strict_em":row["strict_em"]}),flush=True)
    (probe/"episodes.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    summary=[]
    for cue in [False,True]:
        for method in ["full_cache","sink_recent"]:
            group=[r for r in rows if r["cue"]==cue and r["method_id"]==method]
            summary.append({"code_cue":cue,"method":method,"n":len(group),
                "strict_em":sum(r["strict_em"] for r in group)/len(group),
                "extracted_code_em":sum(r["extracted_code_em"] for r in group)/len(group),
                "format_failure_rate":sum(r["format_failure"] for r in group)/len(group)})
    write(probe/"summary.json",{"scope":"Three validation cases, prompt exploration only; no significance or generalization claim",
         "independent_cases":3,"episodes":len(rows),"rows":summary,"final_split_open":False})


if __name__=="__main__":main()
