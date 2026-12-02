"""Physical block eviction shared by the original pilot and T2 diagnostics."""
import math
import time
import torch
from torch.distributions import Categorical

def compact(cache,indices):
 for layer in cache.layers:
  layer.keys=layer.keys.index_select(2,indices).contiguous()
  layer.values=layer.values.index_select(2,indices).contiguous()

def evict(cache,pos,capacity,method,policy,train,rng,delta,action_generator=None,history_features=True,
          diagnostics=None,synchronize=None,capture_candidates=False):
 logs=[];ents=[];dropped=[]
 # Use groups of 16 original positions. Shared across layers/heads, an explicit small-scale adaptation.
 while len(pos)>capacity:
  if synchronize is not None:synchronize()
  decision_started=time.perf_counter()
  group=pos//16;unique=group.unique(sorted=True)
  protected=(pos<8)|(pos>=int(pos.max())-47)
  candidates=[g for g in unique if not bool(protected[group==g].any())]
  if not candidates:raise RuntimeError('Capacity smaller than protected footprint')
  feats=[]
  norms=cache.layers[-1].keys.float().square().mean(dim=(0,1,3)).sqrt()
  vals=cache.layers[-1].values.float().square().mean(dim=(0,1,3)).sqrt()
  for g in candidates:
   m=group==g;age=(pos[m].float().mean()/max(int(pos.max()),1))
   feats.append(torch.stack([age,norms[m].mean()/10,vals[m].mean()/10,torch.tensor(len(pos)/1024,device=pos.device),torch.tensor(capacity/1024,device=pos.device),torch.tensor(delta/1024 if history_features else 0.,device=pos.device),m.float().sum()/16,torch.tensor(float(g)/128,device=pos.device),torch.tensor(1.,device=pos.device)]))
  feats=torch.stack(feats).detach()
  if method=='policy':
   logits=policy(feats);dist=Categorical(logits=logits)
   if train and action_generator is not None:
    # MPS has no independent torch.Generator in the supported PyTorch release.
    # Draw on the generator's device, then score the selected action on the policy device.
    probabilities=dist.probs.to(action_generator.device)
    a=torch.multinomial(probabilities,1,generator=action_generator).squeeze(0).to(logits.device)
   else:a=dist.sample() if train else logits.argmax()
   if train:logs.append(dist.log_prob(a));ents.append(dist.entropy())
   chosen=candidates[int(a)]
   if isinstance(getattr(policy,'action_diagnostics',None),list):
    policy.action_diagnostics.append({'candidates':len(candidates),'rank':int(a),
      'relative_position':float(feats[int(a),0].detach()),
      'entropy':float(dist.entropy().detach()),
      'feature_abs_max':float(feats.abs().max())})
  elif method=='random':chosen=rng.choice(candidates)
  elif method=='norm':chosen=candidates[int(feats[:,1].argmin())]
  elif method=='norm_max':chosen=candidates[int(feats[:,1].argmax())]
  elif method=='position_only':chosen=candidates[int(feats[:,0].argmin())]
  elif method=='oldest':chosen=candidates[-1]
  elif method=='reservoir':
   if not hasattr(rng,'block_priorities'):rng.block_priorities={}
   for g in candidates:
    key=int(g)
    if key not in rng.block_priorities:rng.block_priorities[key]=rng.random()
   chosen=max(candidates,key=lambda g:rng.block_priorities[int(g)])
  else:chosen=candidates[0]
  if synchronize is not None:synchronize()
  scoring_ms=(time.perf_counter()-decision_started)*1000
  keep=(group!=chosen).nonzero().flatten();removed=pos[group==chosen].tolist()
  if diagnostics is not None:
   n=len(candidates);key_scores=feats[:,1].float()*10
   event={'candidate_count':n,'chosen_block':int(chosen),'deleted_positions':removed,
          'chosen_relative_position':float(feats[candidates.index(chosen),0]),
          'key_rms_min':float(key_scores.min()),'key_rms_max':float(key_scores.max()),
          'key_rms_std':float(key_scores.std(unbiased=False)),
          'policy_ms':scoring_ms,'timing_synchronized':synchronize is not None}
   if method=='policy':
    h=float(dist.entropy().detach());ordered=logits.detach().sort(descending=True).values
    event.update(entropy=h,normalized_entropy=h/math.log(n) if n>1 else None,
                 uniform_kl=max(0.,math.log(n)-h),
                 top_two_margin=float(ordered[0]-ordered[1]) if n>1 else None)
   if capture_candidates:event.update(candidate_blocks=[int(g) for g in candidates],features=feats.cpu().tolist())
  if synchronize is not None:synchronize()
  compact_started=time.perf_counter()
  dropped.extend(removed);compact(cache,keep);pos=pos[keep]
  if synchronize is not None:synchronize()
  if diagnostics is not None:
   event['compaction_ms']=(time.perf_counter()-compact_started)*1000
   diagnostics.append(event)
 return pos,logs,ents,dropped

