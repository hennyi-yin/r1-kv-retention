"""Real-model sparse-cache correctness and causal irreversible eviction pilot."""
import argparse
import copy
import json
import math
import random
import time
import torch
from torch import nn
from torch.distributions import Categorical
from transformers import DynamicCache
from r1_common import ROOT,OUT,load,metadata,dump,append,sha

def cache_bytes(cache):
 return sum(x.untyped_storage().nbytes() for l in cache.layers for x in [l.keys,l.values])

def compact(cache,indices):
 for layer in cache.layers:
  layer.keys=layer.keys.index_select(2,indices).contiguous()
  layer.values=layer.values.index_select(2,indices).contiguous()

def forward(model,ids,cache,old_positions,new_positions,visible=None):
 keypos=torch.cat([old_positions,new_positions])
 allow=keypos[None,:]<=new_positions[:,None]
 if visible is not None:allow&=visible[None,:]
 mask=torch.zeros(allow.shape,device='cuda',dtype=torch.bfloat16).masked_fill(~allow,torch.finfo(torch.bfloat16).min)[None,None]
 with torch.no_grad():out=model(input_ids=ids[None],past_key_values=cache,position_ids=new_positions[None],cache_position=new_positions,attention_mask=mask,use_cache=True)
 return out,keypos

def distribution_diff(a,b):
 p=a.float().softmax(-1);q=b.float().softmax(-1);m=(p+q)/2
 js=(.5*(p*(p.clamp_min(1e-20).log()-m.clamp_min(1e-20).log())+q*(q.clamp_min(1e-20).log()-m.clamp_min(1e-20).log()))).sum(-1)
 return {'max_logit_abs':float((a.float()-b.float()).abs().max()),'mean_js':float(js.mean()),'max_js':float(js.max()),'argmax_agreement':float((a.argmax(-1)==b.argmax(-1)).float().mean())}

def engineering(model,tok,folder):
 ids=tok.encode(('A laboratory records item labels and their numbers. Amber is 237. Violet is 641. Copper is 859.\n'*35),return_tensors='pt')[0,:416].cuda()
 empty=torch.empty(0,dtype=torch.long,device='cuda')
 with torch.no_grad():full=model(input_ids=ids[None],use_cache=False).logits
 cache=DynamicCache();o,pos=forward(model,ids[:256],cache,empty,torch.arange(256,device='cuda'))
 prefix=copy.deepcopy(cache);before=cache_bytes(cache)
 o,pos=forward(model,ids[256:288],cache,pos,torch.arange(256,288,device='cuda'))
 noev=distribution_diff(full[:,256:288],o.logits)
 kept=torch.tensor(sorted(set(list(range(8))+list(range(8,224,4))+list(range(224,256)))),device='cuda')
 sparse=copy.deepcopy(prefix);compact(sparse,kept);after=cache_bytes(sparse)
 backing=copy.deepcopy(prefix)
 newpos=torch.arange(256,288,device='cuda')
 os,_=forward(model,ids[256:288],sparse,kept,newpos)
 visible=torch.cat([torch.isin(torch.arange(256,device='cuda'),kept),torch.ones(32,dtype=torch.bool,device='cuda')])
 ob,_=forward(model,ids[256:288],backing,torch.arange(256,device='cuda'),newpos,visible)
 equivalent=distribution_diff(os.logits,ob.logits)
 modified=ids[256:288].clone();modified[-8:]=tok.encode(' totally different future text. '*3,add_special_tokens=False,return_tensors='pt')[0,:8].cuda()
 alternate=copy.deepcopy(prefix);compact(alternate,kept)
 oa,_=forward(model,modified,alternate,kept,newpos)
 causal=distribution_diff(os.logits[:,:24],oa.logits[:,:24])
 deleted=set(range(256))-set(kept.tolist());resident=set(kept.tolist()+newpos.tolist())
 no_resurrection=not bool(deleted&resident)
 report={'no_eviction_chunk_vs_full':noev,'compact_vs_same_state_mask':equivalent,'future_perturbation_first24':causal,'kv_bytes_before':before,'kv_bytes_after_compaction':after,'kept':len(kept),'before_tokens':256,'actual_storage_reduced':after<before,'no_resurrection_after_capacity_growth':no_resurrection,'deleted_positions':sorted(deleted),'persistent_kv_scope':'K/V tensors only; copy workspace and full-backing diagnostic arms counted separately','peak_gpu_allocated_bytes_all_diagnostic_arms':torch.cuda.max_memory_allocated()}
 report['pass']=all(d['max_js']<.001 and d['argmax_agreement']>=.95 for d in [noev,equivalent,causal]) and after<before and no_resurrection
 dump(folder/'engineering.json',report);print(json.dumps(report),flush=True)
 if not report['pass']:raise RuntimeError('Cache engineering gate failed; do not run RL')

class Retainer(nn.Module):
 def __init__(self):super().__init__();self.net=nn.Sequential(nn.Linear(9,32),nn.Tanh(),nn.Linear(32,1))
 def forward(self,x):return self.net(x).squeeze(-1)

def make_episode(tok,seed):
 rng=random.Random(seed);facts=[]
 # Equal template for all facts: no privileged target marker available during eviction.
 labels=rng.sample(range(100,999),32);values=rng.sample(range(1000,9999),32)
 for k,v in zip(labels,values):facts.append(f'Record {k}: the stored code is {v}. This record is confirmed.\n')
 target=rng.randrange(4,24)
 system='Read the records. Later you will be asked for one stored code. Return only its four digits.\n'
 prefix=tok.apply_chat_template([{'role':'user','content':system+''.join(facts)}],tokenize=False,add_generation_prompt=False)
 # Split before chat end so the question arrives only after streaming and evictions.
 suffix='<|im_end|>\n'
 if prefix.endswith(suffix):prefix=prefix[:-len(suffix)]
 query=f'\nQuestion: What is the stored code for Record {labels[target]}? Return only the four digits.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
 return tok.encode(prefix,add_special_tokens=False),tok.encode(query,add_special_tokens=False),str(values[target]),labels[target]

def evict(cache,pos,capacity,method,policy,train,rng,delta):
 logs=[];ents=[];dropped=[]
 # Use groups of 16 original positions. Shared across layers/heads, an explicit small-scale adaptation.
 while len(pos)>capacity:
  group=pos//16;unique=group.unique(sorted=True)
  protected=(pos<8)|(pos>=int(pos.max())-47)
  candidates=[g for g in unique if not bool(protected[group==g].any())]
  if not candidates:raise RuntimeError('Capacity smaller than protected footprint')
  feats=[]
  norms=cache.layers[-1].keys.float().square().mean(dim=(0,1,3)).sqrt()
  vals=cache.layers[-1].values.float().square().mean(dim=(0,1,3)).sqrt()
  for g in candidates:
   m=group==g;age=(pos[m].float().mean()/max(int(pos.max()),1))
   feats.append(torch.stack([age,norms[m].mean()/10,vals[m].mean()/10,torch.tensor(len(pos)/1024,device='cuda'),torch.tensor(capacity/1024,device='cuda'),torch.tensor(delta/1024,device='cuda'),m.float().sum()/16,torch.tensor(float(g)/128,device='cuda'),torch.tensor(1.,device='cuda')]))
  feats=torch.stack(feats).detach()
  if method=='policy':
   dist=Categorical(logits=policy(feats));a=dist.sample() if train else policy(feats).argmax()
   if train:logs.append(dist.log_prob(a));ents.append(dist.entropy())
   chosen=candidates[int(a)]
  elif method=='random':chosen=rng.choice(candidates)
  elif method=='norm':chosen=candidates[int(feats[:,1].argmin())]
  elif method=='oldest':chosen=candidates[-1]
  elif method=='reservoir':
   if not hasattr(rng,'block_priorities'):rng.block_priorities={}
   for g in candidates:
    key=int(g)
    if key not in rng.block_priorities:rng.block_priorities[key]=rng.random()
   chosen=max(candidates,key=lambda g:rng.block_priorities[int(g)])
  else:chosen=candidates[0]
  keep=(group!=chosen).nonzero().flatten();dropped.extend(pos[group==chosen].tolist());compact(cache,keep);pos=pos[keep]
 return pos,logs,ents,dropped

def episode(model,tok,seed,method,policy,train=False,regime='shock',strict_shock=False):
 context,query,gold,target=make_episode(tok,seed);cache=DynamicCache();pos=torch.empty(0,dtype=torch.long,device='cuda');rng=random.Random(seed)
 logs=[];ents=[];trace=[];deleted=set();oldcap=512;nextpos=0
 low=256;high=512
 if regime=='fixed':base=512
 elif regime=='episode_random':base=rng.choice([256,384,512])
 for offset in range(0,len(context),64):
  progress=offset/max(len(context),1)
  cap=(low if .4<=progress<.75 else high) if regime=='shock' else base
  # Optional deployment probe: enforce a capacity drop before processing the next chunk.
  if strict_shock and method!='full' and len(pos)>cap:
   pos,lp,en,drop=evict(cache,pos,cap,method,policy,train,rng,cap-oldcap);logs+=lp;ents+=en;deleted.update(drop)
  before_forward=len(pos)
  if strict_shock and method!='full' and before_forward>cap:raise RuntimeError('Pre-chunk persistent capacity violated')
  # Persistent occupancy is capped after each prefill chunk; up to 64 transient tokens + gather workspace.
  chunk=torch.tensor(context[offset:offset+64],device='cuda');np=torch.arange(nextpos,nextpos+len(chunk),device='cuda');out,pos=forward(model,chunk,cache,pos,np);nextpos+=len(chunk)
  if method!='full':pos,lp,en,drop=evict(cache,pos,cap,method,policy,train,rng,cap-oldcap);logs+=lp;ents+=en;deleted.update(drop)
  trace.append({'position':nextpos,'capacity':cap,'resident':len(pos),'before_forward_resident':before_forward,'chunk_tokens':len(chunk),'kv_bytes':cache_bytes(cache)})
  if deleted&set(pos.tolist()):raise RuntimeError('Evicted token resurrected')
  oldcap=cap
 # Once the question arrives, allow new entries but keep the same hard persistent cap.
 for start in range(0,len(query),32):
  chunk=torch.tensor(query[start:start+32],device='cuda');np=torch.arange(nextpos,nextpos+len(chunk),device='cuda');out,pos=forward(model,chunk,cache,pos,np);nextpos+=len(chunk)
  if method!='full':pos,lp,en,drop=evict(cache,pos,oldcap,method,policy,train,rng,0);logs+=lp;ents+=en;deleted.update(drop)
 tokens=[]
 for _ in range(12):
  t=int(out.logits[0,-1].argmax());tokens.append(t)
  if t==tok.eos_token_id or t==model.generation_config.eos_token_id:break
  np=torch.tensor([nextpos],device='cuda');out,pos=forward(model,torch.tensor([t],device='cuda'),cache,pos,np);nextpos+=1
  if method!='full':pos,lp,en,drop=evict(cache,pos,oldcap,method,policy,train,rng,0);logs+=lp;ents+=en;deleted.update(drop)
 text=tok.decode(tokens,skip_special_tokens=True)
 import re
 found=re.findall(r'\b\d{4}\b',text);reward=float(bool(found) and found[0]==gold)
 return reward,{'seed':seed,'method':method,'regime':regime,'strict_shock':strict_shock,'gold':gold,'target':target,'text':text,'correct':bool(reward),'context_tokens':len(context),'trace':trace,'deleted_count':len(deleted),'no_resurrection':not bool(deleted&set(pos.tolist()))},(torch.stack(logs).sum() if logs else None),(torch.stack(ents).mean() if ents else None)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['engineering','baselines','train','eval'],required=True);ap.add_argument('--output',required=True);ap.add_argument('--limit',type=int,default=16);ap.add_argument('--regime',default='shock',choices=['fixed','episode_random','shock']);ap.add_argument('--checkpoint');ap.add_argument('--seed',type=int,default=7917);ap.add_argument('--strict-shock',action='store_true');ap.add_argument('--eval-seed-start',type=int,default=31000);args=ap.parse_args()
 torch.manual_seed(args.seed);random.seed(args.seed)
 folder=ROOT/args.output
 if folder.exists() and (any(folder.glob('*.jsonl')) or (folder/'engineering.json').exists()):raise RuntimeError('Use a fresh output folder; do not mix experiment records')
 folder.mkdir(parents=True,exist_ok=True);model,tok=load();policy=Retainer().cuda()
 if args.checkpoint:policy.load_state_dict(torch.load(ROOT/args.checkpoint,map_location='cuda',weights_only=True)['policy'])
 (folder/'source.py').write_bytes(__import__('pathlib').Path(__file__).read_bytes())
 (folder/'common_source.py').write_bytes((ROOT/'scripts/r1_common.py').read_bytes())
 dump(folder/'meta.json',{**metadata('bf16'),'args':vars(args),'script_sha256':sha(__file__)})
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
