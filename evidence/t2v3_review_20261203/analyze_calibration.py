"""Re-score T3 saved validation predictions and paired case-cluster bootstrap. No LLM calls."""
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
from t3.common import read_jsonl
from t2v3.tasks import score

cal=json.loads((ROOT/'artifacts/t3_taskp/evidence/calibration.json').read_text())
folder=ROOT/'artifacts/t3_taskp/data/validation'/cal['prompt_version']
labels={l['case_id']:l for l in read_jsonl(folder/'labels.jsonl.gz')}
for r in cal['rows']:
    assert r['case_id'] in labels
    assert score(r['prediction'],labels[r['case_id']]['gold_aliases'])==r['em']
rows=[r for r in cal['rows'] if r['method']!='full_cache']
ids=sorted(labels)
series=[]
for cid in ids:
    group=[r for r in rows if r['case_id']==cid]
    assert len(group)==9
    series.append([[r[k] for r in group] for k in ['proxy_equal','proxy_stratum_weighted','em']])
values=np.array(series,dtype=np.float64)
def rho(x,y):
    x=x-x.mean(axis=-1,keepdims=True);y=y-y.mean(axis=-1,keepdims=True)
    denominator=np.sqrt((x*x).sum(axis=-1)*(y*y).sum(axis=-1))
    return np.divide((x*y).sum(axis=-1),denominator,out=np.full_like(denominator,np.nan),where=denominator>0)
g=np.random.default_rng(20261124)
strata=[[i for i,cid in enumerate(ids) if labels[cid]['position_stratum']==s] for s in ['first','middle','last']]
assert [len(s) for s in strata]==[8,8,8]
indices=np.concatenate([g.choice(s,size=(10000,len(s)),replace=True) for s in strata],axis=1)
sample=values[indices]
y=sample[:,:,2,:].reshape(10000,-1)
e=rho(sample[:,:,0,:].reshape(10000,-1),y)
w=rho(sample[:,:,1,:].reshape(10000,-1),y)
valid=np.isfinite(e)&np.isfinite(w)
observed_e=float(rho(values[:,0,:].reshape(-1),values[:,2,:].reshape(-1)))
observed_w=float(rho(values[:,1,:].reshape(-1),values[:,2,:].reshape(-1)))
result={'scope':'saved_T3_validation_predictions_only_NO_NEW_GPU_INFERENCE','rescored_rows':len(cal['rows']),
 'unique_validation_cases':len(ids),'constrained_rows':len(rows),'bootstrap_unit':'case within position stratum; keep all method/schedule rows paired',
 'bootstrap_resamples':10000,'valid_resamples':int(valid.sum()),'rng_seed':20261124,
 'proxy_equal_r':observed_e,'proxy_weighted_r':observed_w,'weighted_minus_equal_r':observed_w-observed_e,
 'paired_bootstrap_ci95_weighted_minus_equal_r':np.quantile((w-e)[valid],[.025,.975]).tolist(),
 'interpretation':'Descriptive comparison conditional on these baselines/schedules. Not a learned-policy result or final-test evidence.',
 'reward_decision':'Retain predeclared equal-weight surrogate; no reliable evidence to switch.', 'final_split_open':False}
(ROOT/'evidence/t2v3_review_20261203/calibration_analysis.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
