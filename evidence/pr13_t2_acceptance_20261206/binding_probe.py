import contextlib,copy,io,json,sys,tempfile,shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
sys.path.insert(0,str(Path.cwd()/'scripts'))
import t3_v3_run as R
import t3.common as C

# All fixtures are engineering-only; no final tokens, labels, model or GPU are loaded.
p=R.load_json('results/pr13_acceptance_20261206/plan.json')
with tempfile.TemporaryDirectory() as tmp:
 spec=Path(tmp)/'changed_analysis.json';changed=R.load_json(R.SPEC);changed['validation_selected_baseline']='sink_recent';spec.write_text(json.dumps(changed))
 args=SimpleNamespace(plan='results/pr13_acceptance_20261206/plan.json',index=None,pilot_index=None,checkpoint_root=None,output=None)
 with patch.object(R,'SPEC',spec):
  try:
   with contextlib.redirect_stdout(io.StringIO()):R.cmd_preflight(args)
  except SystemExit as e:preflight=str(e)

 # Exercise the run gate with a fake final plan and stubbed I/O before model loading.
 fake=copy.deepcopy(p);fake['split']='final'
 fake_path=Path(tmp)/'fixture-plan.json';fake_path.write_text(json.dumps(fake))
 shutil.copyfile(R.jobs_path('results/pr13_acceptance_20261206/plan.json'),R.jobs_path(fake_path))
 class ReachedModel(Exception):pass
 def stop(*a,**k):raise ReachedModel('CUDA model loader reached despite stale analysis spec')
 args=SimpleNamespace(plan=str(fake_path),allow_final=True,shard=None,limit=None,index=None,pilot_index=None,checkpoint_root=None,output=str(Path(tmp)/'run'),run_id=None)
 with patch.object(R,'SPEC',spec),patch.object(R,'git_state',return_value={'commit':'review-fixture','dirty_tracked_sources':False}),patch.object(R,'verify_inputs',return_value={}),patch.object(R,'scored_inputs',return_value={}),patch.object(R,'resolve_slots',return_value=({}, {'pending':[]})),patch.object(C,'load_tokenizer',return_value=None),patch.object(C,'load_model',side_effect=stop):
  try:R.cmd_run(args)
  except ReachedModel as e:run=str(e)
  except SystemExit as e:run='blocked: '+str(e)
 result={'fixture_scope':'no actual final data, no model, no GPU','changed_spec_preflight':preflight,'changed_spec_final_run':run,'binding_guard_missing':run.startswith('CUDA'),'actual_plan_loader_exercised':True}
 Path('results/pr13_acceptance_20261206/binding_probe.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
