"""Grouped REINFORCE + prefix survival reward, based on the author's v2 trainer.

One atomic file commits one update, including complete group logs, optimizer,
projection/temperature, action RNG and validation choice. This is not PPO/GRPO
clipping or off-policy rollout reuse. No sampled return enters its own baseline.
"""
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import torch

from t2.backends import parameter_hash
from t2.protocol import digest
from t2v2.training import file_hash,save,write
from .contract import VERSION,group_stream,source_identity,validate
from .features import FEATURES,fixed_projection
from .policy import RetainerV3
from .task_adapter import make_case,proxy_reward,strict_em,validate_reward_pair


def group_advantages(rewards):
    """LOO = G/(G-1)*(r-mean(r)); detached and unstandardized for an unbiased baseline."""
    rewards=torch.as_tensor(rewards,dtype=torch.float32).detach()
    if rewards.ndim!=1 or len(rewards)<2 or not torch.isfinite(rewards).all():
        raise ValueError("Finite group of at least two returns required")
    return rewards-(rewards.sum()-rewards)/(len(rewards)-1)


def projection_hash(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def new_policy(config,device):
    return RetainerV3(config["value_dim"],config["projection_seed"],config["content_layer"],
                      config["content_features"],config["history_features"]).to(device)


def load_policy(path,device="cpu",expected_backend=None):
    data=torch.load(path,map_location="cpu",weights_only=True)
    if data.get("schema_version")!=VERSION or data.get("features")!=FEATURES:
        raise ValueError("Expected v3 checkpoint; v2 cannot be relabelled as content-aware")
    config=validate(data["config"])
    if data["config_sha256"]!=digest(config):raise ValueError("Config hash mismatch")
    if expected_backend is not None and data["backend"]!=expected_backend:raise ValueError("Backend mismatch")
    if type(data.get("completed_updates")) is not int or not 0<=data["completed_updates"]<=config["updates"]:
        raise ValueError("Invalid update count")
    policy=new_policy(config,device)
    policy.load_state_dict(data["policy"],strict=True)
    expected=fixed_projection(config["value_dim"],config["projection_seed"])
    if not torch.equal(policy.content_projection.cpu(),expected) or projection_hash(expected)!=data["projection_sha256"]:
        raise ValueError("Fixed projection mismatch")
    if any(not torch.isfinite(p).all() for p in policy.state_dict().values()) or not -4<=float(policy.log_tau)<=2:
        raise ValueError("Invalid weights or temperature")
    return policy.eval(),data


def make_bank(tokenizer,config):
    bank=[make_case(tokenizer,config["task_id"],"train",i) for i in range(config["train_pool_size"])]
    val=[make_case(tokenizer,config["task_id"],"validation",i) for i in range(config["validation_cases"])]
    hashes=set()
    for c,l in bank+val:
        validate_reward_pair(c,l)
        if l["context_hash"] in hashes:raise ValueError("Duplicate context across bank/splits")
        hashes.add(l["context_hash"])
    return bank,val,digest({"train":bank,"validation":val})


def evaluate(backend,policy,config,validation):
    outcomes=[]
    with torch.no_grad():
        for schedule in config["validation_schedules"]:
            for case,label in validation:
                validate_reward_pair(case,label)
                if case["split"]!="validation":raise ValueError("Checkpoint selection is validation-only")
                row,_,_=backend.run(case,schedule,"rl",policy,generate=True,
                    history_features=config["history_features"])
                if row.get("generation_skipped") or row["prediction_raw"] is None:
                    raise ValueError("Validation must generate an answer; proxy reward cannot select checkpoints")
                outcomes.append(strict_em(row["prediction_raw"],label))
    return sum(outcomes)/len(outcomes)


def train(config,backend,output,resume=False,max_updates=None):
    validate(config)
    if max_updates is not None and (type(max_updates) is not int or max_updates<1):raise ValueError("Positive max_updates required")
    identity=copy.deepcopy(backend.identity)
    if identity["precision"]!=config["precision"]:raise ValueError("Precision differs from backend")
    if config["stage"]=="cpu" and not identity.get("mock_NOT_LLM"):
        raise ValueError("CPU smoke configurations require an explicit non-LLM fixture")
    if config["stage"]!="cpu" and identity.get("mock_NOT_LLM"):
        raise ValueError("Fixture outputs cannot populate real experiment jobs")
    if any(p.requires_grad for p in backend.model.parameters()):raise ValueError("Freeze LLM before training")
    if config["stage"]!="cpu" and (next(backend.model.parameters()).device.type!="cuda" or identity.get("backend")!="qwen_cuda"):
        raise ValueError("Real stages require the verified CUDA backend")
    bank,validation,bank_hash=make_bank(backend.tokenizer,config)
    source=source_identity();llm_hash=parameter_hash(backend.model)
    output=Path(output)
    if output.exists() and not resume:raise FileExistsError("New output required, or matching explicit resume")
    output.mkdir(parents=True,exist_ok=True);updates_dir=output/"updates";updates_dir.mkdir(exist_ok=True)
    device=next(backend.model.parameters()).device
    with torch.random.fork_rng(devices=[device] if device.type=="cuda" else []):
        torch.manual_seed(config["policy_seed"]);policy=new_policy(config,device)
    optimizer=torch.optim.Adam(policy.parameters(),lr=config["learning_rate"])
    generator=torch.Generator(device="cpu" if device.type=="mps" else device).manual_seed(config["action_seed"])
    initial_score,best,best_update,completed=None,-math.inf,None,0
    base={"schema_version":VERSION,"features":FEATURES,"config":config,"config_sha256":digest(config),
          "backend":identity,"source":source,"case_bank_sha256":bank_hash,"llm_sha256":llm_hash,
          "projection_sha256":projection_hash(policy.content_projection),"validation_selection_metric":"strict_generated_code_EM"}
    def checkpoint(update,**extra):
        return {**base,"policy":policy.state_dict(),"optimizer":optimizer.state_dict(),
                "action_rng_state":generator.get_state(),"torch_rng_state":torch.get_rng_state(),
                "completed_updates":update,"best_validation":best,"best_update":best_update,
                "initial_validation":initial_score,**extra}
    initial_path=output/"initial.pt"
    if initial_path.exists():
        _,initial=load_policy(initial_path)
        for k in ["config_sha256","source","backend","case_bank_sha256","llm_sha256"]:
            if initial[k]!=base[k]:raise ValueError("Resume provenance mismatch: "+k)
        initial_score=initial["initial_validation"]
        committed=sorted(updates_dir.glob("u*.pt"))
        if [p.name for p in committed]!=[f"u{i:06d}.pt" for i in range(1,len(committed)+1)]:
            raise ValueError("Non-contiguous update commits")
        state=initial
        if committed:
            policy,state=load_policy(committed[-1],device,identity)
            for k in ["config_sha256","source","backend","case_bank_sha256","llm_sha256"]:
                if state[k]!=base[k]:raise ValueError("Resume state mismatch: "+k)
            if state["completed_updates"]!=len(committed):raise ValueError("Checkpoint update count mismatch")
            optimizer=torch.optim.Adam(policy.parameters(),lr=config["learning_rate"])
            optimizer.load_state_dict(state["optimizer"])
            for values in optimizer.state.values():
                for k,v in values.items():
                    if isinstance(v,torch.Tensor) and k!="step":values[k]=v.to(device)
            generator.set_state(state["action_rng_state"].cpu());torch.set_rng_state(state["torch_rng_state"].cpu())
            completed=state["completed_updates"];best=state["best_validation"];best_update=state["best_update"]
        else:policy.load_state_dict(initial["policy"])
    else:
        if any(p.name!="updates" for p in output.iterdir()):raise ValueError("Incomplete setup; fresh directory required")
        initial_score=evaluate(backend,policy,config,validation)
        save(initial_path,checkpoint(0))
    # These are derived from the provenance-checked bank/config, not recovery state.
    # Rebuild after an interruption between the atomic initial commit and sidecar writes.
    write(output/"config.json",config)
    write(output/"case_bank.json",{"sha256":bank_hash,"train":bank,"validation":validation})
    initial_weights=torch.load(initial_path,map_location="cpu",weights_only=True)["policy"]
    write(output/"manifest.json",{**base,"status":"running","completed_updates":completed})
    order=group_stream(config)
    stop=min(config["updates"],completed+max_updates) if max_updates is not None else config["updates"]
    try:
        for update in range(completed+1,stop+1):
            policy.train();groups=[];loss_terms=[];entropy_terms=[];episode_rows=[]
            for group_index in range((update-1)*config["cases_per_update"],update*config["cases_per_update"]):
                pool_index,schedule=order[group_index];case,label=bank[pool_index]
                rewards,logps,entropies,rows=[],[],[],[]
                for rollout_index in range(config["group_size"]):
                    row,logp,entropy=backend.run(case,schedule,"rl",policy,train=True,generator=generator,
                        history_features=config["history_features"],generate=False)
                    if not row.get("generation_skipped") or row["generated_tokens"] or row["query_policy_calls"] or row["query_evictions"]:
                        raise RuntimeError("Training must stop at prefix freeze, without generation")
                    if logp is None or entropy is None:raise RuntimeError("No trainable eviction decisions")
                    reward=proxy_reward(label,row["prefix_kept_positions"])
                    rewards.append(reward);logps.append(logp);entropies.append(entropy)
                    rows.append({**row,"episode_index":group_index*config["group_size"]+rollout_index,
                        "group_index":group_index,"rollout_index":rollout_index,"pool_index":pool_index,
                        "training_setting":config["regime"],"policy_seed":config["policy_seed"],
                        "reward":reward,"reward_metric":config["proxy_reward_version"],"reward_is_EM":False})
                advantages=group_advantages(rewards).to(device)
                loss_terms.append(-(advantages*torch.stack(logps)).mean())
                entropy_terms.append(torch.stack(entropies).mean())
                groups.append({"group_index":group_index,"case_id":case["case_id"],"schedule_id":schedule,
                    "rewards":rewards,"advantages":advantages.cpu().tolist(),"nonconstant":max(rewards)>min(rewards)})
                episode_rows.extend(rows)
            loss=torch.stack(loss_terms).mean()-config["entropy_coefficient"]*torch.stack(entropy_terms).mean()
            optimizer.zero_grad(set_to_none=True);loss.backward()
            if not torch.isfinite(loss) or any(p.grad is None or not torch.isfinite(p.grad).all() for p in policy.parameters()):
                raise RuntimeError("Nonfinite loss or gradients")
            norm=float(torch.nn.utils.clip_grad_norm_(policy.parameters(),config["grad_clip"]))
            optimizer.step();policy.constrain_temperature()
            if not math.isfinite(norm) or any(not torch.isfinite(p).all() for p in policy.parameters()):raise RuntimeError("Nonfinite update")
            value,selected=None,False
            if update%config["validation_every_updates"]==0 or update==config["updates"]:
                value=evaluate(backend,policy.eval(),config,validation);selected=value>best
                if selected:best,best_update=value,update
            logs={"update":update,"episodes":update*config["cases_per_update"]*config["group_size"],
                "proxy_reward_mean":sum(r["reward"] for r in episode_rows)/len(episode_rows),
                "group_signal_fraction":sum(g["nonconstant"] for g in groups)/len(groups),
                "temperature":float(policy.temperature.detach()),"loss":float(loss.detach()),
                "grad_norm_preclip":norm,"entropy":float(torch.stack(entropy_terms).mean().detach())}
            normalized=[e["normalized_entropy"] for r in episode_rows for e in r["action_events"] if e.get("normalized_entropy") is not None]
            logs["normalized_entropy"]=sum(normalized)/len(normalized) if normalized else None
            save(updates_dir/f"u{update:06d}.pt",checkpoint(update,episodes=episode_rows,groups=groups,learning=logs,
                validation={"update":update,"score":value,"selected":selected} if value is not None else None))
            completed=update;print(json.dumps(logs),flush=True)
        if completed!=config["updates"]:
            write(output/"manifest.json",{**base,"status":"paused_at_update_boundary","completed_updates":completed})
            return {"complete":False,"completed_updates":completed,"real_model":not identity.get("mock_NOT_LLM",False)}
        episodes,groups,learning,validations=[],[],[],[{"update":0,"score":initial_score,"selected":False}]
        for p in sorted(updates_dir.glob("u*.pt")):
            state=torch.load(p,map_location="cpu",weights_only=True)
            episodes.extend(state["episodes"]);groups.extend(state["groups"]);learning.append(state["learning"])
            if state["validation"] is not None:validations.append(state["validation"])
        for name,rows in [("episodes",episodes),("groups",groups),("learning",learning),("validation",validations)]:
            tmp=output/(name+".jsonl.tmp");tmp.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows),encoding="utf-8")
            os.replace(tmp,output/(name+".jsonl"))
        save(output/"final.pt",checkpoint(completed))
        best_state=torch.load(updates_dir/f"u{best_update:06d}.pt",map_location="cpu",weights_only=True)
        for k in ["episodes","groups","learning","validation"]:best_state.pop(k,None)
        save(output/"best.pt",best_state)
        loaded,_=load_policy(output/"final.pt",device,identity)
        probe=torch.linspace(-1,1,175,device=device).reshape(7,25)
        delta=sum(float((v.detach().cpu()-initial_weights[k]).square().sum()) for k,v in policy.state_dict().items() if k!="content_projection")**.5
        integrity={"finite_gradients":all(math.isfinite(r["grad_norm_preclip"]) for r in learning),
            "controller_delta_l2":delta,"checkpoint_logits_identical":torch.equal(loaded(probe),policy(probe)),
            "projection_unchanged":torch.equal(policy.content_projection.detach().cpu(),initial_weights["content_projection"]),
            "backend_weights_unchanged":parameter_hash(backend.model)==llm_hash,
            "backend_frozen_no_grads":all(not p.requires_grad and p.grad is None for p in backend.model.parameters()),
            "train_episodes":len(episodes),"case_groups":len(groups),"unique_train_cases":len({r["case_id"] for r in episodes}),
            "training_generated_tokens":sum(r["generated_tokens"] for r in episodes),
            "query_policy_calls":sum(r["query_policy_calls"] for r in episodes),
            "query_evictions":sum(r["query_evictions"] for r in episodes),
            "group_signal_fraction":sum(g["nonconstant"] for g in groups)/len(groups),
            "nominal_token_weighted_capacity":sum(r["schedule_stats"]["weighted_budget"] for r in episodes)/(1024*len(episodes)),
            "realized_token_weighted_occupancy":sum(t["chunk_tokens"]*t["resident_tokens_after_append"] for r in episodes for t in r["prefix_trace"])/(1024*len(episodes)),
            "initial_validation":initial_score,"best_validation":best,"best_update":best_update,
            "real_model":not identity.get("mock_NOT_LLM",False)}
        integrity["pass"]=bool(delta>0 and all(integrity[k] for k in ["finite_gradients","checkpoint_logits_identical",
            "projection_unchanged","backend_weights_unchanged","backend_frozen_no_grads"]) and
            integrity["training_generated_tokens"]==integrity["query_policy_calls"]==integrity["query_evictions"]==0)
        if source_identity()!=source:raise RuntimeError("Source changed during run")
        write(output/"integrity.json",integrity)
        hashes={p.name:file_hash(p) for p in output.iterdir() if p.is_file() and p.name not in ["manifest.json","failure.json"]}
        hashes.update({p.relative_to(output).as_posix():file_hash(p) for p in updates_dir.glob("u*.pt")})
        write(output/"manifest.json",{**base,"status":"complete" if integrity["pass"] else "failed_integrity",
                                      "completed_updates":completed,"artifact_sha256":hashes})
        if not integrity["pass"]:raise RuntimeError("Training integrity failure")
        return integrity
    except Exception as error:
        write(output/"failure.json",{"type":type(error).__name__,"reason":str(error),"committed_updates":completed})
        raise
