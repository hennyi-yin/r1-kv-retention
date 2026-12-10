import json, sys, time, traceback
from pathlib import Path
root=Path('/Users/kaffy/Documents/RL/Project/r1-kv-retention-t2-supp-20261210')
sys.path.insert(0,str(root/'tools'))
sys.path.insert(0,str(root/'scripts'))
import t2_supp_index as I
import t3_v3_run as R
started=time.monotonic()
runs=Path('/Users/kaffy/Documents/RL/Project/r1-kv-retention-t2-b5-20261209/results/t1_formal_v31_20261207/runs')
try:
    indexes,receipt=I.audit(runs,origin='reused')
    out=Path('Z:/output/native_reused_indexes')
    I.write_indexes(out,indexes,receipt)
    result={'scope':'Original twelve real runs only; NOT twenty new training runs',
            'pass':receipt['pass'],'seconds':time.monotonic()-started,
            'counts':{s:{k:i[k] for k in ('expected','complete_real_runs','pass')} for s,i in indexes.items()},
            'issues':receipt['issues']}
except Exception:
    result={'pass':False,'error':traceback.format_exc(),'seconds':time.monotonic()-started}
Path('Z:/output/native_receipt.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
print(json.dumps(result),flush=True)
raise SystemExit(0 if result['pass'] else 1)
