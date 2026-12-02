# 恢复执行：保留旧目录，按原96条/设置重跑，逐阶段下载备份
from pathlib import Path
import sys, os, json, hashlib, tempfile, subprocess, shutil, importlib.metadata
from google.colab import files
try:
    installed = importlib.metadata.version('transformers')
except importlib.metadata.PackageNotFoundError:
    installed = None
if installed != '4.57.6':
    subprocess.run([sys.executable,'-m','pip','install','-q','transformers==4.57.6'],check=True)
import torch
assert torch.cuda.is_available(), '需要GPU运行时'
PRECISION = 'bf16' if torch.cuda.get_device_capability()[0] >= 8 else 'fp16'
REPO = Path('/content/t2_workspace/r1-kv-retention')
assert (REPO/'scripts/t2_run.py').is_file(), '源代码缺失，请先恢复代码包'
export = json.loads((REPO/'EXPORT_MANIFEST.json').read_text())
for relative, expected in export['files_sha256'].items():
    if relative.startswith('scripts/') and relative.endswith('.py'):
        assert hashlib.sha256((REPO/relative).read_bytes()).hexdigest() == expected, '源代码校验失败：'+relative
os.environ['HF_HOME'] = '/content/t2_huggingface'
os.environ['R1_DEVICE'] = 'cuda'
os.environ['R1_PRECISION'] = PRECISION
parent = Path('/content/t2_results'); parent.mkdir(parents=True,exist_ok=True)
RUN_ROOT = Path(tempfile.mkdtemp(prefix='t2_m2_retry_',dir=str(parent)))
RUN_TAG = RUN_ROOT.name
CONFIG_DIR, GATE_DIR, RUNS_DIR = [RUN_ROOT/name for name in ['configs','gate','runs']]
RUNS_DIR.mkdir()
REGIMES = ['fixed','episode_random','shock']
CLI = [sys.executable,str(REPO/'scripts/t2_run.py'),'--device','cuda','--precision',PRECISION]
Path('/content/t2_active_run.json').write_text(json.dumps({'run_root':str(RUN_ROOT),'repo':str(REPO),'precision':PRECISION},indent=2))
print('独立输出目录：',RUN_ROOT,flush=True)
print('硬件：',torch.cuda.get_device_name(),'精度：',PRECISION,flush=True)
def run_cli(*args):
    label = args[0] + '-' + (str(args[args.index('--output')+1]).split('/')[-1] if '--output' in args else 'check')
    print('Starting:',label,flush=True)
    log = RUN_ROOT/(label+'.log')
    with log.open('w') as stream:
        result = subprocess.run(CLI+[str(a) for a in args],cwd=REPO,stdout=stream,stderr=subprocess.STDOUT)
    if result.returncode:
        print(log.read_text()[-12000:],flush=True)
        raise RuntimeError('阶段失败，已保存日志：'+str(log))
    print('Finished:',label,flush=True)
    return result
def backup_stage(label):
    archive_path = shutil.make_archive('/content/'+RUN_TAG+'_'+label,'zip',root_dir=RUN_ROOT)
    print('已生成阶段备份：',archive_path,flush=True)
    files.download(archive_path)
run_cli('prepare','--output',CONFIG_DIR)
run_cli('preflight','--output',RUN_ROOT/'preflight.json')
run_cli('gate','--output',GATE_DIR)
backup_stage('gate_complete')
for regime in REGIMES:
    run_id = f'm2-{regime}-s7917'
    run_cli('train','--config',CONFIG_DIR/f'{run_id}.json','--gate',GATE_DIR/'gate.json','--output',RUNS_DIR/run_id)
    print(regime,json.loads((RUNS_DIR/run_id/'integrity.json').read_text()),flush=True)
    backup_stage('train_'+regime)
run_cli('audit','--configs',CONFIG_DIR,'--runs',RUNS_DIR,'--stage','m2','--output',RUN_ROOT/'m2_audit.json')
for regime in REGIMES:
    run_id = f'm2-{regime}-s7917'
    methods = ['policy','recent','norm','random','full'] if regime=='shock' else ['policy']
    run_cli('pilot-eval','--checkpoint',RUNS_DIR/run_id/'best.pt','--gate',GATE_DIR/'gate.json','--output',RUN_ROOT/'evaluation'/regime,'--cases',32,'--methods',*methods)
    backup_stage('eval_'+regime)
rows=[]
for regime in REGIMES:
    for row in json.loads((RUN_ROOT/'evaluation'/regime/'summary.json').read_text())['rows']:
        rows.append({**row,'training_regime':regime if row['method']=='policy' else 'baseline'})
import pandas as pd
display(pd.DataFrame(rows))
(RUN_ROOT/'T2_PILOT_COMPLETE.json').write_text(json.dumps({'T2_training_and_validation_complete':True,'whole_project_M2_complete':False,'remaining':['T3 natural task','T1 system profiling','sample-size freeze']},indent=2))
backup_stage('complete')
print('T2训练与validation完成。自然任务、系统成本与最终样本量冻结仍需T1/T3接入。',flush=True)
