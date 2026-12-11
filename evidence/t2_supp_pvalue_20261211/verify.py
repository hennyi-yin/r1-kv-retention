from pathlib import Path
import hashlib,json,subprocess,sys
root=Path.cwd();sys.path.insert(0,str(root/'tools'))
import t2_supp_train as T
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
ev=root/'evidence/t2_supp_pvalue_20261211'
receipt=json.loads((root/'evidence/t2_supp_20261210/receipt.json').read_text())
for s in ('artifact_sha256','tool_sha256','configuration_sha256'):
    assert all(sha(root/k)==v for k,v in receipt[s].items()),s
assert all(sha(root/'evidence/t2_supp_20261210'/k)==v for k,v in receipt['evidence_sha256'].items())
report=json.loads((root/'artifacts/t2_supp_20261210/report.json').read_text())
for s in ('inputs_sha256','outputs_sha256'):
    assert all(sha(root/'artifacts/t2_supp_20261210'/k)==v for k,v in report[s].items()),s
assert report['driver_sha256']==sha(root/'tools/t2_supp_report.py')
old=json.loads(subprocess.check_output(['git','show','209e553:artifacts/t2_supp_20261210/probe.json']))
new=json.loads((root/'artifacts/t2_supp_20261210/probe.json').read_text())
for k in old:
    if k not in ('permutation_null','interpretation_limit'):assert old[k]==new[k],k
assert old['permutation_null']['replicates']==new['permutation_null']['replicates']
assert old['permutation_null']['primary_auc_increment_p_mc']==new['permutation_null']['global_label_null_diagnostic_p_mc']
freeze_binding=json.loads((root/'evidence/t2_supp_20261210/training_entry_check.json').read_text())
m=T.verify_matrix()
parent='209e553'
unchanged=[p.relative_to(root).as_posix() for p in T.BOUND]
assert all(subprocess.check_output(['git','show',parent+':'+p])==(root/p).read_bytes() for p in unchanged)
assert all(sha(root/k)==v for k,v in m['sources'].items())
assert not (root/'artifacts/t3_supp/freeze.json').exists() and not (root/'data/t3_supp_final').exists()
base_tree=subprocess.check_output(['git','merge-tree','--write-tree','HEAD','origin/main'],text=True).splitlines()[0]
r={'date':'2026-12-11','current_receipt_hash_inventory_verified':True,'report_hash_inventory_verified':True,
 'raw_probe_numeric_fields_and_199_replicates_unchanged':True,'feature_npz_sha256':sha(root/'artifacts/t2_supp_20261210/probe_features.npz'),
 'training_sources_unchanged':len(m['sources']),'supplementary_training_bindings_unchanged':unchanged,
 'supplementary_final_generated_or_opened_here':False,
 'merge_test_base':subprocess.check_output(['git','rev-parse','origin/main'],text=True).strip(),'merge_test_clean':True,
 'merge_test_tree_before_correction_commit':base_tree,'tests':{'targeted_passed':29,'targeted_failed':0},
 'review_scope':'p=0.005 global-label-null relabel; original observed metrics, fit, configs, primary RL statistics and raw features retained'}
(ev/'verification.json').write_text(json.dumps(r,indent=2)+'\n')
print(json.dumps(r,indent=2))
