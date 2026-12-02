"""Build a self-contained Colab handoff: one notebook, no separate source ZIP."""
import base64
import hashlib
import json
from pathlib import Path
import zlib

import nbformat

ROOT=Path(__file__).resolve().parents[1]


def build():
    paths=sorted((ROOT/"scripts/t2").glob("*.py"))+sorted((ROOT/"scripts/t2v2").glob("*.py"))
    paths += [ROOT/"scripts/r1_common.py",ROOT/"scripts/r1_feasibility.py",ROOT/"scripts/t2v2_run.py",ROOT/"scripts/t2_t3_export.py",
              ROOT/"docs/T3_M1_PROTOCOL.md",ROOT/"docs/T2_T3_COMPATIBILITY.md"]
    sources={p.relative_to(ROOT).as_posix():p.read_text(encoding="utf-8") for p in paths}
    payload=base64.b64encode(zlib.compress(json.dumps(sources).encode(),9)).decode()
    source_digest=hashlib.sha256(json.dumps(sources,sort_keys=True).encode()).hexdigest()
    cells=[]
    def md(text):cells.append(nbformat.v4.new_markdown_cell(text))
    def code(text):cells.append(nbformat.v4.new_code_cell(text))
    md("""# T2 × T3 · prefix-v2 兼容训练

单个笔记本内含本次源代码，不需另上传源ZIP。旧 t2-v1 checkpoint不能用于这里。

先选择GPU，依次完成新版gate和三设置pilot。主训练默认关闭，必须先记录真实队列与冻结配置。
这里不生成或访问final/test。自然任务由T3提供inputs/labels后经同一runner评估。

每次更新保存可恢复状态；若会话存储丢失，页面历史输出不能恢复checkpoint。可选保存到自己的Drive。
最终只需保留一个完整结果包，阶段单元格不会反复触发下载。
""")
    code("""import sys, subprocess, json, os, tempfile, hashlib, base64, zlib
from pathlib import Path
subprocess.run([sys.executable,'-m','pip','install','-q','transformers==4.57.6'],check=True)
import torch
from packaging.version import Version
assert Version(torch.__version__.split('+')[0]) >= Version('2.6')
assert torch.cuda.is_available(), '请先选择 GPU 运行时。'
PRECISION='bf16' if torch.cuda.get_device_capability()[0]>=8 else 'fp16'
print({'GPU':torch.cuda.get_device_name(),'precision':PRECISION,'torch':str(torch.__version__)})
""")
    code(f"""# Embedded source checksum: {source_digest}
PAYLOAD={payload!r}
sources=json.loads(zlib.decompress(base64.b64decode(PAYLOAD)))
assert hashlib.sha256(json.dumps(sources,sort_keys=True).encode()).hexdigest()=={source_digest!r}
REPO=Path(tempfile.mkdtemp(prefix='t2v2_source_',dir='/content'))
for name,text in sources.items():
    destination=(REPO/name).resolve()
    assert destination.is_relative_to(REPO.resolve())
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(text, encoding="utf-8")
os.environ['HF_HOME']='/content/t2v2_huggingface'
print('Source:',REPO)
""")
    md("""## 新实验输出目录

只在开始新实验时运行此格。恢复已存在实验直接运行下面的恢复/队列格。
若选择Drive，授权由你在Google界面完成；默认会话目录需要结束前手动下载完整包。
""")
    code("""SAVE_TO_DRIVE=False
RESUME_RUN_ROOT='' # 若恢复Drive中的旧实验，填写原实验根目录完整路径。
if SAVE_TO_DRIVE:
    from google.colab import drive
    drive.mount('/content/drive')
    base=Path('/content/drive/MyDrive/R1_T2_prefix_v2')
else:
    base=Path('/content/t2v2_results')
base.mkdir(parents=True,exist_ok=True)
if RESUME_RUN_ROOT:
    RUN_ROOT=Path(RESUME_RUN_ROOT).resolve(strict=True)
    previous=json.loads((RUN_ROOT/'run_context.json').read_text())
    assert previous['precision']==PRECISION, '不能跨精度恢复同一个run。'
    assert previous['source_digest']==hashlib.sha256(json.dumps(sources,sort_keys=True).encode()).hexdigest(), '请使用原版本笔记本恢复源码。'
else:
    RUN_ROOT=Path(tempfile.mkdtemp(prefix='prefix_v2_',dir=base))
state={'repo':str(REPO),'root':str(RUN_ROOT),'precision':PRECISION,
       'source_digest':hashlib.sha256(json.dumps(sources,sort_keys=True).encode()).hexdigest()}
Path('/content/t2v2_active_run.json').write_text(json.dumps(state))
(RUN_ROOT/'run_context.json').write_text(json.dumps(state))
print('Run:',RUN_ROOT)
""")
    recovery="""import json,sys,subprocess,os
from pathlib import Path
state=json.loads(Path('/content/t2v2_active_run.json').read_text())
REPO,RUN_ROOT=Path(state['repo']),Path(state['root'])
assert (REPO/'scripts/t2v2_run.py').is_file(), '源码已丢失；从本笔记本恢复源码并核对source hash后继续。'
CLI=[sys.executable,str(REPO/'scripts/t2v2_run.py'),'--device','cuda','--precision',state['precision']]
def run_cli(*args):
    return subprocess.run(CLI+[str(a) for a in args],cwd=REPO,check=True)
"""
    md("## 配置与工程 gate")
    code(recovery+"""
configs=RUN_ROOT/'configs'
if not configs.exists():run_cli('prepare','--output',configs)
gate=RUN_ROOT/'gate'
if not (gate/'gate.json').exists():run_cli('gate','--output',gate)
print(json.loads((gate/'gate.json').read_text()))
""")
    md("""## 三设置短训与checkpoint索引

可重复运行。已完成同配置作业会经审计后跳过；中断作业从已提交的更新恢复。
不把mock/CPU诊断计作真实训练，不混合设备、精度或源码。
""")
    code(recovery+"""
run_cli('queue','--stage','pilot','--configs',RUN_ROOT/'configs','--runs',RUN_ROOT/'runs',
        '--gate',RUN_ROOT/'gate/gate.json','--resume')
run_cli('audit','--stage','pilot','--configs',RUN_ROOT/'configs','--runs',RUN_ROOT/'runs',
        '--output',RUN_ROOT/'pilot_checkpoint_index.json')
""")
    md("## 初始策略与启发式配对诊断")
    code(recovery+"""
out=RUN_ROOT/'diagnostics'
if not out.exists():
    run_cli('diagnose','--checkpoint',RUN_ROOT/'runs/v2-pilot-shock-s7917/best.pt',
            '--gate',RUN_ROOT/'gate/gate.json','--cases','6','--output',out)
print(json.loads((out/'summary.json').read_text())['rows'])
""")
    md("""## 合并主训练（默认不启动）

先完成T3自然任务对接、资源队列估算，并将真实freeze.json放入本实验根目录。
此格不自动写入“已审核”标志，不打开最终测试集。九个主checkpoint完成后再验收T2.4。
""")
    code(recovery+"""
RUN_MAIN=False
if RUN_MAIN:
    freeze=RUN_ROOT/'freeze.json'
    assert freeze.is_file(), '先记录与实际九配置、源码相符的冻结结果。'
    run_cli('queue','--stage','main','--configs',RUN_ROOT/'configs','--runs',RUN_ROOT/'main_runs',
            '--gate',RUN_ROOT/'gate/gate.json','--freeze',freeze,'--resume')
else:
    print('主训练保持关闭。')
""")
    md("""## 只生成一个完整结果包

左侧Files找到打印出的ZIP，右键Download；没有阶段下载弹窗。归档完成后保留完整包即可。
""")
    code(recovery+"""
import shutil,hashlib
archive=Path(shutil.make_archive('/content/'+RUN_ROOT.name+'_complete','zip',root_dir=RUN_ROOT))
print('手动下载:',archive)
print('SHA256:',hashlib.sha256(archive.read_bytes()).hexdigest())
""")
    nb=nbformat.v4.new_notebook(cells=cells,metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"accelerator":"GPU"})
    nbformat.validate(nb)
    path=ROOT/"notebooks/T2_T3_PrefixV2.ipynb"
    nbformat.write(nb,path)
    print(json.dumps({"notebook":str(path),"source_files":len(sources),"source_digest":source_digest}))
    return path


if __name__=="__main__":build()
