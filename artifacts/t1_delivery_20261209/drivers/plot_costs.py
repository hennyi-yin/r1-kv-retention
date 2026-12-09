import csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path.cwd();out=ROOT/'artifacts/t1_delivery_20261209/costs';out.mkdir(parents=True,exist_ok=True)
rows=list(csv.DictReader((ROOT/'results/t1_cost_v31_20261208/attempt00/cost_table.csv').open(encoding='utf-8')))
def label(r):
    if r['method']=='rl':return {'main':{'fixed':'RL fixed','episode_random':'RL random budget','shock':'RL shock'},'ablation':{'shock':'No-content ablation'},'control':{'fixed':'Task U control'}}[r['stage']][r['regime']]
    if r['method']=='untrained':return 'Untrained'
    return {'sink_recent':'Sink + recent','k_norm':'K-norm','random':'Random','position_prior':'Position prior','oracle':'Oracle (privileged)','full_cache':'Full cache (ref.)','closed_book':'Closed book (ref.)'}[r['method']]
order=['Sink + recent','K-norm','Random','Position prior','RL fixed','RL random budget','RL shock','No-content ablation','Task U control','Untrained','Oracle (privileged)']
tasks=[('synthetic_priority','Task P'),('synthetic_code','Task U'),('squad_qa','SQuAD')]
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,axes=plt.subplots(3,2,figsize=(12,12),gridspec_kw={'width_ratios':[1,1]})
for i,(task,title) in enumerate(tasks):
    data=sorted([r for r in rows if r['task']==task and r['schedule']=='fixed_448'],key=lambda r:order.index(label(r)))
    labels=[label(r) for r in data];colors=['#2874a6' if r['method'] in ['rl','untrained'] else '#7f8c8d' if r['method']=='oracle' else '#d68910' for r in data]
    for ax,metric,heading in [(axes[i,0],'median_policy_ms','Selection / controller'),(axes[i,1],'median_compaction_ms','Physical compaction')]:
        ax.barh(labels,[float(r[metric]) for r in data],color=colors)
        ax.invert_yaxis();ax.set_xlabel('Median per episode (ms)');ax.set_title(title+' — '+heading);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
fig.suptitle('Trained-policy system costs at fixed prefix capacity 448',fontsize=14)
fig.text(.5,.012,'CUDA BF16, RTX 5070; 2 validation cases/task, 2 repeats, per-role warmups.\nInstrumented CUDA synchronization; external GPU exclusivity not guaranteed. Oracle is privileged.',ha='center',fontsize=8)
fig.tight_layout(rect=(0,.045,1,.965))
for ext in ['png','pdf']:fig.savefig(out/('selection_compaction_fixed448.'+ext),dpi=180)
plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(14,5.4))
memory=[]
for ax,(task,title) in zip(axes,tasks):
    keep=['Random','RL shock'] if task!='synthetic_code' else ['Sink + recent','Task U control']
    data=[r for r in rows if r['task']==task and ((r['schedule']=='fixed_448' and label(r) in keep) or r['method']=='full_cache')]
    data.sort(key=lambda r:(r['method']!='full_cache',label(r)))
    labels=[label(r) for r in data];y=list(range(len(data)))
    ax.barh([v-.17 for v in y],[float(r['max_resident_KV_MiB']) for r in data],height=.32,label='Resident peak')
    ax.barh([v+.17 for v in y],[float(r['max_transient_append_KV_MiB']) for r in data],height=.32,label='Transient prefix append peak')
    ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlabel('Process KV tensor storage (MiB)');ax.set_title(title);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
    memory.extend(data)
handles,legend_labels=axes[0].get_legend_handles_labels()
fig.legend(handles,legend_labels,loc='upper center',bbox_to_anchor=(.5,.92),ncol=2,fontsize=8)
fig.suptitle('Resident and temporary append KV storage',fontsize=14)
fig.text(.5,.015,'Constrained methods use fixed_448; full cache is an unconstrained reference.\nResident peak includes query/answer appends; append peak is measured during prefix streaming. Maxima across matched observations.',ha='center',fontsize=8)
fig.tight_layout(rect=(0,.08,1,.87))
for ext in ['png','pdf']:fig.savefig(out/('resident_transient_KV.'+ext),dpi=180)
plt.close(fig)
compact=[]
for r in rows:
    if r['schedule']!='fixed_448' and r['method'] not in ['full_cache','closed_book']:continue
    compact.append({'task':r['task'],'role':label(r),'episodes':r['episodes'],'policy_seeds':r['policy_seeds'],
        **{k:r[k] for k in ['median_total_ms','median_policy_ms','median_compaction_ms','max_resident_KV_MiB','max_GPU_allocated_GiB','max_incremental_GPU_MiB']}})
with (out/'fixed448_and_references.csv').open('w',encoding='utf-8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(compact[0]));w.writeheader();w.writerows(compact)
print(json.dumps([r for r in compact if r['role'] in ['RL shock','Task U control','Random','Full cache (ref.)']],indent=2))
