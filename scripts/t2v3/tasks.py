"""Task P (priority records): synthetic retrieval with content structure, for T2 v3.

Every case is a 1,024-token prefix of 64 sixteen-token blocks, aligned with the runtime's 16-token eviction
groups (position // 16):

- blocks 0-2: chat header and instruction (48 tokens);
- 36 record blocks, one record per block: 8 ACTIVE, 28 ARCHIVED, e.g. ``Record 482 (ACTIVE): code 7391.``;
- 25 noise blocks, e.g. ``Log: system nominal, no action required.``.

Records and noise are shuffled uniformly, so ACTIVE records are spread over all positions and neither
"keep recent" nor "keep oldest" can win; only content can. The question asks for one ACTIVE record. Eight ACTIVE
blocks are 128 tokens, so with the protected sink and recent window a policy can keep all of them even at the
256-token low capacity.

Labels (never policy inputs):
- ``gold_aliases``: the asked record's code; strict four-digit scoring, as Task U.
- ``evidence_token_span``: the asked code's digits.
- ``askable_spans``: the code digits of all eight ACTIVE records; the training proxy reward is the fraction of
  these spans fully retained at the prefix freeze.
- ``block_kinds``: header / active / archived / noise per block, for the privileged oracle and failure analysis.

IDs are ``synp-v3-<seed>``; seeds 51000+ train, 52000+ validation, 53000+ final (same namespace rule as T3).
Inputs and labels are separate dicts, as in ``t2v2.tasks``.
"""
import random
import re

from t2.protocol import MODEL_REVISION
from t2v2.contract import SPLIT_START
from t2v2.tasks import context_hash
from t2v2.tasks import score as _score

VERSION = "synp-v3"
TASK_ID = "synthetic_priority"
BLOCK, PREFIX, HEADER_BLOCKS = 16, 1024, 3
N_RECORDS, N_ACTIVE = 36, 8
N_NOISE = PREFIX // BLOCK - HEADER_BLOCKS - N_RECORDS  # 25
MAX_NEW_TOKENS = 12
# (asked status, other status). The default pair is used for train, validation and final; the alternative pair
# exists only for the optional wording-generalization check and must be declared before final is generated.
MARKERS = {"default": ("ACTIVE", "ARCHIVED"), "alt": ("LIVE", "CLOSED")}
NOISE = ["Log: system nominal, no action required.", "Log: scheduled backup finished without errors.",
         "Log: heartbeat received from the monitor.", "Log: cache warmed, nothing to report.",
         "Log: routine check passed, no changes.", "Log: queue empty, worker idle."]
HEADER = ("You are reading an operations log of numbered records, each marked {active} or {archived}, mixed "
          "with routine log lines. You will be asked for the code of one {active} record.")
QUESTION = "Question: What is the code of Record {label}? Return only its four digits."


def _pad(tok, text, width):
    """``text`` plus ' -' fillers and a line break, exactly ``width`` tokens (the last filler absorbs the break)."""
    for k in range(width + 1):
        line = text + " -" * k + "\n"
        n = len(tok.encode(line, add_special_tokens=False))
        if n == width:
            return line
        if n > width:
            break
    raise ValueError(f"Cannot fit {text!r} into {width} tokens")


def _digit_span(tok, ids, code):
    """Token offsets of the four code digits inside one record's ids (Qwen tokenizes digits one by one)."""
    pieces = [tok.decode([i]) for i in ids]
    for s in range(len(pieces) - 3):
        if pieces[s:s + 4] == list(code) and pieces[s - 1].strip() == "" and "code" in pieces[s - 2]:
            return s, s + 4
    raise ValueError(f"Code {code} not tokenized as four digits")


def synthetic_priority(tok, split, index, cue=True, markers="default"):
    """One Task P case: (inputs, labels). Deterministic in (split, index, cue, markers)."""
    if split not in SPLIT_START or not 0 <= index < 1000:
        raise ValueError("Split/index outside the T3 namespace")
    active, archived = MARKERS[markers]
    seed = SPLIT_START[split] + index
    rng = random.Random(f"{VERSION}:{seed}")
    labels = rng.sample(range(100, 1000), N_RECORDS)
    codes = [str(c) for c in rng.sample(range(1000, 10000), N_RECORDS)]
    stratum = ["first", "middle", "last"][index % 3]
    for _ in range(1000):  # shuffle until the stratum's third holds an ACTIVE record (almost always the first try)
        kinds = ["active"] * N_ACTIVE + ["archived"] * (N_RECORDS - N_ACTIVE) + ["noise"] * N_NOISE
        rng.shuffle(kinds)
        kinds = ["header"] * HEADER_BLOCKS + kinds
        third = [b for b, k in enumerate(kinds) if k == "active" and min(2, b * 3 // len(kinds)) == "fml".index(stratum[0])]
        if third:
            break
    else:
        raise RuntimeError("No ACTIVE record in the stratum")
    target_block = rng.choice(third)

    head = tok.apply_chat_template([{"role": "user", "content": "\x00"}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    chat_open, chat_close = head.split("\x00")
    opening = len(tok.encode(chat_open, add_special_tokens=False))
    lines = [_pad(tok, HEADER.format(active=active, archived=archived), HEADER_BLOCKS * BLOCK - opening)]
    record_of_block, r, noise_order = {}, 0, rng.choices(range(len(NOISE)), k=N_NOISE)
    for b, kind in enumerate(kinds[HEADER_BLOCKS:], HEADER_BLOCKS):
        if kind == "noise":
            lines.append(_pad(tok, NOISE[noise_order.pop()], BLOCK))
        else:
            status = active if kind == "active" else archived
            lines.append(_pad(tok, f"Record {labels[r]} ({status}): code {codes[r]}.", BLOCK))
            record_of_block[b] = r
            r += 1
    content = "".join(lines) + QUESTION.format(label=labels[record_of_block[target_block]])
    text = chat_open + content + chat_close + ("Code:" if cue else "")
    ids = tok.encode(text, add_special_tokens=False)
    prefix, query = ids[:PREFIX], ids[PREFIX:]

    # The joint tokenization must equal the block layout: every block is exactly one line.
    piece_ids = tok.encode(chat_open, add_special_tokens=False) + [i for l in lines for i in tok.encode(l, add_special_tokens=False)]
    if piece_ids != prefix or len(prefix) != PREFIX:
        raise AssertionError("Prefix tokens do not follow the 16-token block layout")
    spans = {}
    for b, rec in record_of_block.items():
        s, e = _digit_span(tok, prefix[b * BLOCK:(b + 1) * BLOCK], codes[rec])
        spans[b] = [b * BLOCK + s, b * BLOCK + e]
        assert tok.decode(prefix[spans[b][0]:spans[b][1]]) == codes[rec]
    target = record_of_block[target_block]
    stop = tok.eos_token_id
    prompt_version = f"{VERSION}-qwen3-nonthinking" + ("-code-cue" if cue else "") + ("" if markers == "default" else "-" + markers)
    case = {"case_id": f"{VERSION}-{seed}", "task_id": TASK_ID, "split": split, "prefix_ids": prefix,
            "query_ids": query, "decode": {"strategy": "greedy", "max_new_tokens": MAX_NEW_TOKENS,
                                           "stop_token_ids": [stop] if stop is not None else []},
            "prompt_version": prompt_version, "model_revision": MODEL_REVISION}
    label = {"case_id": case["case_id"], "task_id": TASK_ID, "split": split, "gold_aliases": [codes[target]],
             "evidence_token_span": spans[target_block], "evidence_block": target_block,
             "askable_spans": [spans[b] for b in sorted(spans) if kinds[b] == "active"],
             "block_kinds": kinds, "position_stratum": stratum, "article_id": None,
             "context_hash": context_hash(prefix), "prompt_version": prompt_version,
             "target_record_index": target, "generator_seed": seed, "markers": markers}
    return case, label


def score(prediction, aliases, task_id=TASK_ID):
    """Strict four-digit exact match, the same scorer as Task U."""
    if task_id == TASK_ID:
        task_id = "synthetic_code"
    return _score(prediction, aliases, task_id)


def askable_retained(label, kept_positions):
    """Training proxy reward: fraction of ACTIVE code spans fully retained at the prefix freeze."""
    kept = set(kept_positions)
    spans = label["askable_spans"]
    return sum(all(p in kept for p in range(s, e)) for s, e in spans) / len(spans)


def validate_pair(case, label, allow_final=False):
    for key in ["case_id", "task_id", "split", "prompt_version"]:
        if case.get(key) != label.get(key):
            raise ValueError("Input/label join mismatch: " + key)
    if case["split"] not in (["train", "validation", "final"] if allow_final else ["train", "validation"]):
        raise ValueError("Final split is closed to training/tuning")
    if case["task_id"] != TASK_ID or len(case["prefix_ids"]) != PREFIX:
        raise ValueError("Not a Task P case")
    if context_hash(case["prefix_ids"]) != label["context_hash"]:
        raise ValueError("Context hash mismatch")
    if len(label["askable_spans"]) != N_ACTIVE or label["evidence_token_span"] not in label["askable_spans"]:
        raise ValueError("Asked record must be one of the ACTIVE records")
    if not re.fullmatch(r"[0-9]{4}", label["gold_aliases"][0]):
        raise ValueError("Task P labels are one four-digit code")
    return case, label
