import argparse, hashlib, importlib.util, json, sys
from pathlib import Path
from types import SimpleNamespace

p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--source',type=Path,required=True);a=p.parse_args()
root=a.root;source=a.source;out=source/'results/t1_review18';out.mkdir(exist_ok=True)
sys.path.insert(0,str(root/'scripts'))
import t3_v3_analysis as A
import t3_v3_report as R
import t3_v3_run as V
from t3.common import read_jsonl,load_json,obj_hash,dump_json
sha=lambda path:'sha256:'+hashlib.sha256(Path(path).read_bytes()).hexdigest()
proof=load_json(root/'artifacts/t3_v3/final/provenance.json')
for name,h in proof['outputs_sha256'].items():
    assert sha(root/name)==h,('published output hash',name,sha(root/name),h)
print('All committed T3 output hashes match provenance',flush=True)
final=source/'results/t1_final_v31_20261208';scored=final/'scored.jsonl'
assert sha(scored)==proof['b3_reaudit']['t1_scored_sha256']
configs={x.name:load_json(x) for x in final.glob('shard_*/run_config_*.json')}
for name,h in proof['run_configs_sha256'].items():
    paths=list(final.glob('shard_*/'+name));assert len(paths)==1 and sha(paths[0])==h
labels=[source/name for name in proof['labels_sha256']]
for path in labels:assert sha(path)==proof['labels_sha256'][path.relative_to(source).as_posix()]
rows=list(read_jsonl(scored));plan,jobs=V.load_plan(root/'artifacts/t3_v3/final_plan.json')
coverage=V.coverage(plan,jobs,rows,configs);assert not any(coverage.values()),coverage
print('20,544 scored rows, 12 run configs, all labels and strict coverage verified',flush=True)
spec=load_json(A.SPEC);assert obj_hash(spec)==proof['analysis_spec_sha256_canonical']
result=A.analyze(rows,configs,spec);expected=load_json(root/'artifacts/t3_v3/final/analysis.json')
assert result==expected,'Fresh analysis differs'
dump_json(out/'analysis.json',result)
print('Full 10,000-resample analysis exactly matches PR18',flush=True)
report=R.build(SimpleNamespace(spec=str(A.SPEC),summary=str(root/'artifacts/t3_v3/final/analysis.json'),scored=[str(scored)],scope='final',output=str(out/'report'),per_group=2,labels=list(map(str,labels))))
for name in ['tables.md','failure_examples.jsonl','failure_examples.md']:
    assert sha(out/'report'/name)==sha(root/'artifacts/t3_v3/final/report'/name),name
print('Main tables and all 1,152 failure-example classifications reproduce byte-for-byte',flush=True)
modspec=importlib.util.spec_from_file_location('failure_driver',root/'artifacts/t3_v3/final/drivers/failure_analysis.py');F=importlib.util.module_from_spec(modspec);modspec.loader.exec_module(F)
decomp=F.decomposition(rows);examples=[e for e in read_jsonl(out/'report/failure_examples.jsonl') if 'annotation' in e];notes=F.annotate(examples,rows)
assert decomp==load_json(root/'artifacts/t3_v3/final/evidence_decomposition.json')
assert notes==list(read_jsonl(root/'artifacts/t3_v3/final/failure_annotations.jsonl'))
assert F.markdown(decomp,notes)==(root/'artifacts/t3_v3/final/failure_analysis.md').read_text(encoding='utf-8')
receipt={'pass':True,'reviewed_head':'69a7f33ec22d6e4d5225924e440a08b8c04009fc','rows':len(rows),'runs':len(configs),'analysis_exact':True,'failure_examples':len(examples),'failure_cells':len(list(read_jsonl(out/'report/failure_examples.jsonl'))),'coverage':coverage,'output_hashes_verified':len(proof['outputs_sha256']),'scored_sha256':sha(scored),'labels_sha256':proof['labels_sha256']}
dump_json(out/'review_receipt.json',receipt)
print(json.dumps(receipt),flush=True)
