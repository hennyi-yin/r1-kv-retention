import sys,json,time,traceback
from pathlib import Path
root=Path('/Users/kaffy/Documents/RL/Project/r1-kv-retention-supp-review-20261210')
sys.path[:0]=[str(root/'scripts'),str(root/'tools')]
import t3_supp_run as E
started=time.monotonic()
try:
    spec,matrix=E.declared()
    plan,jobs=E.build_plan('development',spec['seeds'],3)
    args=['main=Z:/output/native_reused_indexes/main_index.json','ablation=Z:/output/native_reused_indexes/ablation_index.json']
    resolved,report=E.resolve_slots(plan,E.R.needed_slots(jobs),args)
    result={'scope':'PR22 consumer reads actual original-run indexes from new T2 audit tool; no new training',
            'reviewed_head':'640d8aaacef25cd6288cf7c238d778f0e7e3abb2',
            'pass':len(resolved)==12 and len(report['pending'])==20,
            'checkpoint_report':report,'jobs':len(jobs),'baselines':E.HEURISTICS,
            'seconds':time.monotonic()-started}
except BaseException:
    result={'pass':False,'error':traceback.format_exc()}
Path('Z:/output/native_t3_receipt.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
print(json.dumps(result),flush=True)
raise SystemExit(0 if result['pass'] else 1)
