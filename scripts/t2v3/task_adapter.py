"""T2 reward adapter around T3's Task P and the author's unchanged Task U."""
import re
from t2v2.tasks import synthetic, score
from t3.common import context_hash
from t3.data import decode_settings
from .tasks import DIGIT_IDS, MAX_NEW_TOKENS, synthetic_priority, validate_pair as validate_priority

# CPU unit-test cases use fake token ids; they get only the structural checks below and can never pass as
# Qwen data (every real case carries a Task P/Task U prompt version and is fully validated).
CPU_FIXTURE_VERSION="CPU_fixture_NOT_QWEN"


def uniform(tok,split,index):
    case,label=synthetic(tok,split,index,cue=True)
    case={**case,"decode":decode_settings(case["decode"]["max_new_tokens"])}
    pieces=[tok.decode([i]) for i in case["prefix_ids"]]
    text="".join(pieces)
    boundaries=[0]
    for piece in pieces:boundaries.append(boundaries[-1]+len(piece))
    spans=[]
    for match in re.finditer(r"Record [0-9]{3}: the stored code is ([0-9]{4})",text):
        a,b=match.span(1)
        chosen=[i for i in range(len(pieces)) if boundaries[i]<b and boundaries[i+1]>a]
        if not chosen:raise ValueError("Task U code has no token span")
        span=[chosen[0],chosen[-1]+1]
        if tok.decode(case["prefix_ids"][span[0]:span[1]])!=match.group(1):raise ValueError("Task U span replay failed")
        spans.append(span)
    if len(spans)!=32:raise ValueError("Task U proxy requires all 32 record codes, not the future queried target")
    return case,{**label,"context_hash":context_hash(case["prefix_ids"]),
                 "askable_spans":spans,"proxy_label_version":"uniform-all-records-v1"}


def make_case(tok,task_id,split,index):
    if task_id=="synthetic_priority":return synthetic_priority(tok,split,index,cue=True)
    if task_id=="synthetic_code":return uniform(tok,split,index)
    raise ValueError("Unsupported training task")


def validate_reward_pair(case,label):
    if {"gold_aliases","evidence_token_span","askable_spans","block_kinds","position_stratum"}&set(case):
        raise ValueError("Labels must never be part of runner inputs")
    if case["split"] not in ["train","validation"]:raise ValueError("Final is closed to v3 training/tuning")
    if label["context_hash"]!=context_hash(case["prefix_ids"]):raise ValueError("Context hash mismatch")
    fixture=case.get("prompt_version")==CPU_FIXTURE_VERSION
    decode=case.get("decode",{})
    if decode.get("strategy")!="greedy" or decode.get("max_new_tokens")!=MAX_NEW_TOKENS or not decode.get("stop_token_ids"):
        raise ValueError("Decoding must be greedy with 12 new tokens and stop tokens")
    query=case.get("query_ids")
    if not isinstance(query,list) or not query or any(type(i) is not int or i<0 for i in query):
        raise ValueError("Nonempty integer query required")
    if fixture:pass
    elif case["task_id"]=="synthetic_priority":validate_priority(case,label)
    else:
        if decode!=decode_settings(MAX_NEW_TOKENS):raise ValueError("Task U decoding differs from the shared settings")
        gold=label.get("gold_aliases") or [""];a,b=label["evidence_token_span"]
        if len(gold)!=1 or "".join(str(DIGIT_IDS.index(i)) for i in case["prefix_ids"][a:b] if i in DIGIT_IDS)!=gold[0] or b-a!=4:
            raise ValueError("Task U gold code is not the four digits at the evidence span")
        from t2v2.tasks import validate_pair
        validate_pair(case,{**label,"context_hash":label["context_hash"].removeprefix("sha256:")})
    spans=label.get("askable_spans")
    if not spans or any(type(a) is not int or type(b) is not int or not 0<=a<b<=len(case["prefix_ids"]) for a,b in spans):
        raise ValueError("Valid nonempty askable spans required")
    if len({tuple(s) for s in spans})!=len(spans):raise ValueError("Duplicate askable span")
    ordered=sorted(spans)
    if any(a[1]>b[0] for a,b in zip(ordered,ordered[1:])):raise ValueError("Overlapping askable spans")
    if case["task_id"]=="synthetic_priority":
        kinds=label.get("block_kinds",[])
        if len(kinds)!=64 or kinds.count("active")!=8:
            raise ValueError("Task P requires exactly eight ACTIVE blocks")
        blocks=[a//16 for a,b in spans]
        if len(set(blocks))!=8 or any(kinds[a//16]!="active" or (b-1)//16!=a//16 for a,b in spans):
            raise ValueError("Each askable span must belong to a distinct ACTIVE block")
    elif len(spans)!=32:
        raise ValueError("Task U proxy must include all 32 record codes")
    return case,label


def proxy_reward(label,kept_positions):
    spans=label.get("askable_spans")
    if not spans or any(type(a) is not int or type(b) is not int or not 0<=a<b for a,b in spans):
        raise ValueError("Proxy reward needs valid askable spans")
    kept=set(kept_positions)
    return sum(all(p in kept for p in range(a,b)) for a,b in spans)/len(spans)


def strict_em(prediction,label):
    return score(prediction,label["gold_aliases"],"synthetic_code")
