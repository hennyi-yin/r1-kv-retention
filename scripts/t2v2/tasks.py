"""T3 input/label separation, prompt replay, and strict reward scoring."""
import hashlib
import random
import re
import string
from .contract import PROMPT, SCORER, SPLIT_START
from t2.protocol import MODEL_REVISION, digest

QA_SCORER = "t3-squad-normalized-em-v1"


def scorer_version(task_id):
    if task_id == "synthetic_code":
        return SCORER
    if task_id == "squad_qa":
        return QA_SCORER
    raise ValueError("Unsupported task scorer")


def score(prediction, aliases, task_id="synthetic_code"):
    if not aliases or not all(isinstance(a, str) for a in aliases):
        raise ValueError("Nonempty string gold aliases required")
    if task_id == "synthetic_code":
        prediction = prediction.strip()
        return float(bool(re.fullmatch(r"[0-9]{4}", prediction)) and prediction in aliases)
    if task_id != "squad_qa":
        raise ValueError("Unsupported task scorer")
    def normalize(text):
        text = text.lower().translate(str.maketrans("", "", string.punctuation))
        return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())
    normalized = normalize(prediction)
    return float(bool(normalized) and any(normalized == normalize(a) for a in aliases if normalize(a)))


def context_hash(ids):
    return digest(list(ids))


def render(tok, document, question, cue=False):
    content = document+"\n\nQuestion: "+question
    text = tok.apply_chat_template([{"role": "user", "content": content}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if cue:
        text += "Code:"
    # Slice the jointly tokenized prompt at a tokenizer boundary, never re-encode pieces.
    marker = text.rindex("\n\nQuestion: ")
    encoded = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    split = next(i for i, (_, end) in enumerate(encoded["offset_mapping"]) if end > marker)
    ids = encoded["input_ids"]
    prefix, query = ids[:split], ids[split:]
    assert prefix+query == tok.encode(text, add_special_tokens=False)
    assert all(end <= marker for _, end in encoded["offset_mapping"][:split])
    return prefix, query, text, encoded["offset_mapping"][:split]


def synthetic(tok, split, index, prefix_tokens=1024, cue=False):
    if split not in SPLIT_START or not 0 <= index < 1000:
        raise ValueError("Split/index outside T3 namespace")
    seed = SPLIT_START[split]+index
    rng = random.Random(seed)
    labels = rng.sample(range(100, 999), 32)
    values = rng.sample(range(1000, 9999), 32)
    facts = [f"Record {k}: the stored code is {v}. This record is confirmed.\n" for k, v in zip(labels, values)]
    stratum = ["first", "middle", "last"][index % 3]
    eligible = {"first": range(0, 11), "middle": range(11, 21), "last": range(21, 32)}[stratum]
    target = rng.choice(list(eligible))
    instruction = "Read the records. Later answer one question with exactly four digits and no explanation.\n"
    question = f"What is the stored code for Record {labels[target]}? Return only its four digits."
    # Neutral padding precedes facts, so it does not artificially become the most recent evidence.
    # One punctuation token at a time preserves complete evidence and an exact common prefix size.
    padding = ""
    for _ in range(prefix_tokens+1):
        document = instruction+padding+"\n"+"".join(facts)
        prefix, query, rendered, offsets = render(tok, document, question, cue)
        if len(prefix) == prefix_tokens:
            break
        if len(prefix) > prefix_tokens:
            raise ValueError("Cannot fit complete evidence at the declared prefix length")
        padding += " ." * max(1, prefix_tokens-len(prefix))
    else:
        raise ValueError("Padding failed to reach exact prefix length")
    needle = str(values[target])
    target_record = facts[target]
    begin = rendered.index(target_record)+target_record.index(needle)
    end = begin+len(needle)
    evidence = [i for i, (a, b) in enumerate(offsets) if b > begin and a < end]
    if not evidence:
        raise ValueError("Evidence absent from prefix")
    stop = tok.eos_token_id
    case = {"case_id": f"syn-v1-{seed}", "task_id": "synthetic_code", "split": split,
            "prefix_ids": prefix, "query_ids": query,
            "decode": {"strategy": "greedy", "max_new_tokens": 12,
                       "stop_token_ids": [stop] if stop is not None else []},
            "prompt_version": PROMPT+("-code-cue" if cue else ""),
            "model_revision": MODEL_REVISION}
    label = {"case_id": case["case_id"], "task_id": case["task_id"], "split": split,
             "gold_aliases": [needle], "evidence_token_span": [evidence[0], evidence[-1]+1],
             "position_stratum": stratum, "article_id": None,
             "context_hash": context_hash(prefix), "prompt_version": case["prompt_version"],
             "target_record_index": target, "generator_seed": seed}
    return case, label


def validate_pair(case, label, allow_final=False):
    for key in ["case_id", "task_id", "split"]:
        if case.get(key) != label.get(key):
            raise ValueError("Input/label join mismatch: "+key)
    if case["split"] not in (["train", "validation", "final"] if allow_final else ["train", "validation"]):
        raise ValueError("Final split is closed to training/tuning")
    for key in ["prefix_ids", "query_ids"]:
        if not case.get(key) or any(type(i) is not int or i < 0 for i in case[key]):
            raise ValueError("Invalid token IDs")
    if context_hash(case["prefix_ids"]) != label["context_hash"]:
        raise ValueError("Context hash mismatch")
    start, end = label["evidence_token_span"]
    if not 0 <= start < end <= len(case["prefix_ids"]):
        raise ValueError("Evidence outside prefix")
    decode = case["decode"]
    if decode["strategy"] != "greedy" or type(decode["max_new_tokens"]) is not int or not 1 <= decode["max_new_tokens"] <= 32:
        raise ValueError("Unsupported decoding")
    if case["task_id"] == "synthetic_code" and decode["max_new_tokens"] != 12:
        raise ValueError("Synthetic decoding limit mismatch")
    if not isinstance(decode["stop_token_ids"], list) or any(type(i) is not int or i < 0 for i in decode["stop_token_ids"]):
        raise ValueError("Invalid stop tokens")
    if case["task_id"] not in ["synthetic_code", "squad_qa"]:
        raise ValueError("Unsupported task")
    if case["task_id"] == "synthetic_code" and (len(label["gold_aliases"]) != 1 or
            not re.fullmatch(r"[0-9]{4}",label["gold_aliases"][0])):
        raise ValueError("Synthetic labels require one four-digit ASCII string")
    score("", label["gold_aliases"], case["task_id"])
    return case, label
