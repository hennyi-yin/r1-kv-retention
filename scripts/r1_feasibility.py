"""Real-model sparse-cache correctness and causal irreversible eviction pilot."""
import argparse
import copy
import json
import hashlib
import math
import random
import time
import torch
from torch import nn
from torch.distributions import Categorical
from transformers import DynamicCache
from r1_common import ROOT,OUT,load,metadata,dump,append,sha,runtime_device,runtime_dtype,runtime_precision

DEVICE=runtime_device()

def cache_bytes(cache):
 return sum(x.untyped_storage().nbytes() for l in cache.layers for x in [l.keys,l.values])

from t2.eviction import compact, evict

def forward(model,ids,cache,old_positions,new_positions,visible=None):
 keypos=torch.cat([old_positions,new_positions])
 allow=keypos[None,:]<=new_positions[:,None]
 if visible is not None:allow&=visible[None,:]
 mask=torch.zeros(allow.shape,device=DEVICE,dtype=runtime_dtype()).masked_fill(~allow,torch.finfo(runtime_dtype()).min)[None,None]
 with torch.no_grad():out=model(input_ids=ids[None],past_key_values=cache,position_ids=new_positions[None],cache_position=new_positions,attention_mask=mask,use_cache=True)
 return out,keypos

def distribution_diff(a,b):
 p=a.float().softmax(-1);q=b.float().softmax(-1);m=(p+q)/2
 js=(.5*(p*(p.clamp_min(1e-20).log()-m.clamp_min(1e-20).log())+q*(q.clamp_min(1e-20).log()-m.clamp_min(1e-20).log()))).sum(-1)
 return {'max_logit_abs':float((a.float()-b.float()).abs().max()),'mean_js':float(js.mean()),'max_js':float(js.max()),'argmax_agreement':float((a.argmax(-1)==b.argmax(-1)).float().mean())}

def engineering(model,tok,folder):
 ids=tok.encode(('A laboratory records item labels and their numbers. Amber is 237. Violet is 641. Copper is 859.\n'*35),return_tensors='pt')[0,:416].to(DEVICE)
 empty=torch.empty(0,dtype=torch.long,device=DEVICE)
 with torch.no_grad():full=model(input_ids=ids[None],use_cache=False).logits
 cache=DynamicCache();o,pos=forward(model,ids[:256],cache,empty,torch.arange(256,device=DEVICE))
 prefix=copy.deepcopy(cache);before=cache_bytes(cache)
 o,pos=forward(model,ids[256:288],cache,pos,torch.arange(256,288,device=DEVICE))
 noev=distribution_diff(full[:,256:288],o.logits)
 kept=torch.tensor(sorted(set(list(range(8))+list(range(8,224,4))+list(range(224,256)))),device=DEVICE)
 sparse=copy.deepcopy(prefix);compact(sparse,kept);after=cache_bytes(sparse)
 backing=copy.deepcopy(prefix)
 newpos=torch.arange(256,288,device=DEVICE)
 os,_=forward(model,ids[256:288],sparse,kept,newpos)
 visible=torch.cat([torch.isin(torch.arange(256,device=DEVICE),kept),torch.ones(32,dtype=torch.bool,device=DEVICE)])
 ob,_=forward(model,ids[256:288],backing,torch.arange(256,device=DEVICE),newpos,visible)
 equivalent=distribution_diff(os.logits,ob.logits)
 modified=ids[256:288].clone();modified[-8:]=tok.encode(' totally different future text. '*3,add_special_tokens=False,return_tensors='pt')[0,:8].to(DEVICE)
 alternate=copy.deepcopy(prefix);compact(alternate,kept)
 oa,_=forward(model,modified,alternate,kept,newpos)
 causal=distribution_diff(os.logits[:,:24],oa.logits[:,:24])
 deleted=set(range(256))-set(kept.tolist());resident=set(kept.tolist()+newpos.tolist())
 no_resurrection=not bool(deleted&resident)
 report={'no_eviction_chunk_vs_full':noev,'compact_vs_same_state_mask':equivalent,'future_perturbation_first24':causal,'kv_bytes_before':before,'kv_bytes_after_compaction':after,'kept':len(kept),'before_tokens':256,'actual_storage_reduced':after<before,'no_resurrection_after_capacity_growth':no_resurrection,'deleted_positions':sorted(deleted),'persistent_kv_scope':'K/V tensors only; copy workspace and full-backing diagnostic arms counted separately','peak_gpu_allocated_bytes_all_diagnostic_arms':torch.cuda.max_memory_allocated() if DEVICE=='cuda' else None,'mps_current_allocated_bytes_all_diagnostic_arms':torch.mps.current_allocated_memory() if DEVICE=='mps' else None,'device':DEVICE}
 report['pass']=all(d['max_js']<.001 and d['argmax_agreement']>=.95 for d in [noev,equivalent,causal]) and after<before and no_resurrection
 dump(folder/'engineering.json',report);print(json.dumps(report),flush=True)
 if not report['pass']:raise RuntimeError('Cache engineering gate failed; do not run RL')

class Retainer(nn.Module):
 def __init__(self):super().__init__();self.net=nn.Sequential(nn.Linear(9,32),nn.Tanh(),nn.Linear(32,1))
 def forward(self,x):return self.net(x).squeeze(-1)

def make_episode(tok,seed,target_index=None):
 rng=random.Random(seed);facts=[]
 # Equal template for all facts: no privileged target marker available during eviction.
 labels=rng.sample(range(100,999),32);values=rng.sample(range(1000,9999),32)
 for k,v in zip(labels,values):facts.append(f'Record {k}: the stored code is {v}. This record is confirmed.\n')
 target=rng.randrange(4,24) if target_index is None else target_index
 if not 0<=target<32:raise ValueError('target_index outside records')
 system='Read the records. Later you will be asked for one stored code. Return only its four digits.\n'
 prefix=tok.apply_chat_template([{'role':'user','content':system+''.join(facts)}],tokenize=False,add_generation_prompt=False)
 # Split before chat end so the question arrives only after streaming and evictions.
 suffix='<|im_end|>\n'
 if prefix.endswith(suffix):prefix=prefix[:-len(suffix)]
 query=f'\nQuestion: What is the stored code for Record {labels[target]}? Return only the four digits.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
 return tok.encode(prefix,add_special_tokens=False),tok.encode(query,add_special_tokens=False),str(values[target]),labels[target]

def episode(model,tok,seed,method,policy,train=False,regime='shock',strict_shock=False,task=None,schedule_id=None,action_generator=None,history_features=True):
 if task is not None and 'context_ids' in task:
  context,query,gold,target=task['context_ids'],task['query_ids'],task['gold'],task.get('target_index')
 else:context,query,gold,target=make_episode(tok,seed,None if task is None else task['target_index'])
 cache=DynamicCache();pos=torch.empty(0,dtype=torch.long,device=DEVICE);rng=random.Random(seed)
 decisions=0
 def evict_current(cache,pos,capacity,method,policy,train,rng,delta):
  nonlocal decisions
  result=evict(cache,pos,capacity,method,policy,train,rng,delta,action_generator,history_features)
  decisions+=len({p//16 for p in result[3]})
  return result
 logs=[];ents=[];trace=[];deleted=set();oldcap=512;nextpos=0
 low=256;high=512
 if regime=='fixed':base=512
 elif regime=='episode_random':base=rng.choice([256,384,512])
 if schedule_id is not None:
  from t2.protocol import chunk_plan
  plan=chunk_plan(len(context),schedule_id)
 else:plan=[{'start':s,'end':min(s+64,len(context)),'capacity':None} for s in range(0,len(context),64)]
 for entry in plan:
  offset=entry['start']
  progress=offset/max(len(context),1)
  cap=entry['capacity'] if schedule_id is not None else ((low if .4<=progress<.75 else high) if regime=='shock' else base)
  # Optional deployment probe: enforce a capacity drop before processing the next chunk.
  if strict_shock and method!='full' and len(pos)>cap:
   pos,lp,en,drop=evict_current(cache,pos,cap,method,policy,train,rng,cap-oldcap);logs+=lp;ents+=en;deleted.update(drop)
  before_forward=len(pos)
  if strict_shock and method!='full' and before_forward>cap:raise RuntimeError('Pre-chunk persistent capacity violated')
  # Persistent occupancy is capped after each prefill chunk; up to 64 transient tokens + gather workspace.
  chunk=torch.tensor(context[offset:entry['end']],device=DEVICE);np=torch.arange(nextpos,nextpos+len(chunk),device=DEVICE);out,pos=forward(model,chunk,cache,pos,np);nextpos+=len(chunk)
  if method!='full':pos,lp,en,drop=evict_current(cache,pos,cap,method,policy,train,rng,cap-oldcap);logs+=lp;ents+=en;deleted.update(drop)
  trace.append({'phase':'context','position':nextpos,'capacity':cap,'resident':len(pos),'before_forward_resident':before_forward,'chunk_tokens':len(chunk),'kv_bytes':cache_bytes(cache)})
  if deleted&set(pos.tolist()):raise RuntimeError('Evicted token resurrected')
  oldcap=cap
 # Once the question arrives, allow new entries but keep the same hard persistent cap.
 for start in range(0,len(query),32):
  before_forward=len(pos)
  chunk=torch.tensor(query[start:start+32],device=DEVICE);np=torch.arange(nextpos,nextpos+len(chunk),device=DEVICE);out,pos=forward(model,chunk,cache,pos,np);nextpos+=len(chunk)
  if method!='full':pos,lp,en,drop=evict_current(cache,pos,oldcap,method,policy,train,rng,0);logs+=lp;ents+=en;deleted.update(drop)
  trace.append({'phase':'query','position':nextpos,'capacity':oldcap,'resident':len(pos),'before_forward_resident':before_forward,'chunk_tokens':len(chunk),'kv_bytes':cache_bytes(cache)})
  if deleted&set(pos.tolist()):raise RuntimeError('Evicted token resurrected in query')
 tokens=[]
 for _ in range(12):
  t=int(out.logits[0,-1].argmax());tokens.append(t)
  eos=model.generation_config.eos_token_id
  if t==tok.eos_token_id or (t in eos if isinstance(eos,list) else t==eos):break
  before_forward=len(pos)
  np=torch.tensor([nextpos],device=DEVICE);out,pos=forward(model,torch.tensor([t],device=DEVICE),cache,pos,np);nextpos+=1
  if method!='full':pos,lp,en,drop=evict_current(cache,pos,oldcap,method,policy,train,rng,0);logs+=lp;ents+=en;deleted.update(drop)
  trace.append({'phase':'decode','position':nextpos,'capacity':oldcap,'resident':len(pos),'before_forward_resident':before_forward,'chunk_tokens':1,'kv_bytes':cache_bytes(cache)})
  if deleted&set(pos.tolist()):raise RuntimeError('Evicted token resurrected in decode')
 text=tok.decode(tokens,skip_special_tokens=True)
 import re
 found=re.findall(r'\b\d{4}\b',text);reward=float(bool(found) and found[0]==gold)
 content_hash=hashlib.sha256(json.dumps({'context_ids':context,'query_ids':query,'gold':gold},sort_keys=True).encode()).hexdigest()
 return reward,{'seed':seed,'method':method,'regime':regime,'strict_shock':strict_shock,'gold':gold,'target':target,'text':text,'correct':bool(reward),'context_tokens':len(context),'trace':trace,'deleted_count':len(deleted),'decision_count':decisions,'schedule_id':schedule_id,'case_content_sha256':content_hash,'scorer_version':'synthetic-extracted-code-v1','no_resurrection':not bool(deleted&set(pos.tolist()))},(torch.stack(logs).sum() if logs else None),(torch.stack(ents).mean() if ents else None)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['engineering','baselines','train','eval'],required=True);ap.add_argument('--output',required=True);ap.add_argument('--limit',type=int,default=16);ap.add_argument('--regime',default='shock',choices=['fixed','episode_random','shock']);ap.add_argument('--checkpoint');ap.add_argument('--seed',type=int,default=7917);ap.add_argument('--strict-shock',action='store_true');ap.add_argument('--eval-seed-start',type=int,default=31000);args=ap.parse_args()
 torch.manual_seed(args.seed);random.seed(args.seed)
 folder=ROOT/args.output
 if folder.exists() and (any(folder.glob('*.jsonl')) or (folder/'engineering.json').exists()):raise RuntimeError('Use a fresh output folder; do not mix experiment records')
 folder.mkdir(parents=True,exist_ok=True);model,tok=load();policy=Retainer().to(DEVICE)
 if args.checkpoint:policy.load_state_dict(torch.load(ROOT/args.checkpoint,map_location=DEVICE,weights_only=True)['policy'])
 (folder/'source.py').write_bytes(__import__('pathlib').Path(__file__).read_bytes())
 (folder/'common_source.py').write_bytes((ROOT/'scripts/r1_common.py').read_bytes())
 dump(folder/'meta.json',{**metadata(runtime_precision()),'args':vars(args),'script_sha256':sha(__file__)})
 if args.mode=='engineering':engineering(model,tok,folder);return
 if not json.loads((OUT/'r1_engineering/engineering.json').read_text())['pass']:raise RuntimeError('Engineering gate required')
 methods=['full','recent','random','norm','oldest','reservoir'] if args.mode=='baselines' else ['policy']
 opt=torch.optim.Adam(policy.parameters(),lr=.002);initial={k:v.clone() for k,v in policy.state_dict().items()};running=.5
 for method in methods:
  for i in range(args.limit):
   seed=(args.eval_seed_start if args.mode in ['baselines','eval'] else 41000)+i
   started=time.perf_counter();r,record,lp,en=episode(model,tok,seed,method,policy,args.mode=='train',args.regime,args.strict_shock)
   if args.mode=='train' and lp is not None:
    loss=-(r-running)*lp-.01*en;opt.zero_grad();loss.backward();gn=float(torch.nn.utils.clip_grad_norm_(policy.parameters(),1.));opt.step();running=.9*running+.1*r
    record.update(loss=float(loss.detach()),grad_norm=gn)
   record['seconds']=time.perf_counter()-started;append(folder/'episodes.jsonl',record)
   print(json.dumps({k:v for k,v in record.items() if k not in ['trace']}),flush=True)
 if args.mode=='train':
  torch.save({'policy':policy.state_dict(),'regime':args.regime,'seed':args.seed},folder/'policy.pt');dump(folder/'integrity.json',{'controller_delta_l2':sum(float((v-initial[k]).square().sum()) for k,v in policy.state_dict().items())**.5,'llm_gradient_count':sum(p.grad is not None for p in model.parameters()),'llm_frozen':all(not p.requires_grad for p in model.parameters())})

if __name__=='__main__':main()
