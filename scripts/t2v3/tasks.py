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
- ``askable_weights``: for each askable span, the probability that it is the asked record under the generator's
  question distribution (stratum uniform over the three thirds, then uniform over the ACTIVE records in that
  third). ``askable_retained(..., weighted=True)`` is the stratum-weighted proxy; the equal-weight proxy is the
  default. Which one tracks generated EM is checked on validation (``scripts/t3_taskp.py calibrate``).
- ``asked_record``: the asked record number (three digits), also checked against the query and the evidence block.
- ``block_kinds``: header / active / archived / noise per block, for the privileged oracle and failure analysis.

IDs are ``synp-v3-<seed>``; seeds 51000+ train, 52000+ validation, 53000+ final (same namespace rule as T3).
Inputs and labels are separate dicts, as in ``t2v2.tasks``.
"""
import random
import re

from t2.protocol import MODEL_REVISION
from t2v2.contract import SPLIT_START
from t3.common import context_hash  # v3 handoff uses T3's tagged SHA256 representation
from t3.data import decode_settings, in_protected_tail
from t2v2.tasks import score as _score

VERSION = "synp-v3"
TASK_ID = "synthetic_priority"
BLOCK, PREFIX, HEADER_BLOCKS = 16, 1024, 3
N_RECORDS, N_ACTIVE = 36, 8
N_NOISE = PREFIX // BLOCK - HEADER_BLOCKS - N_RECORDS  # 25
MAX_NEW_TOKENS = 12
DIGIT_IDS = list(range(15, 25))  # pinned Qwen3 tokenizer: "0".."9" are single tokens 15..24 (checked at generation)
STRATA = ["first", "middle", "last"]
LABEL_KEYS = ["case_id", "task_id", "split", "gold_aliases", "evidence_token_span", "evidence_block", "askable_spans",
              "askable_weights", "asked_record", "block_kinds", "position_stratum", "evidence_in_protected_tail",
              "article_id", "context_hash", "prompt_version", "target_record_index", "generator_seed", "markers"]
CASE_KEYS = ["case_id", "task_id", "split", "prefix_ids", "query_ids", "decode", "prompt_version", "model_revision"]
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


def third_of(block):
    """Position stratum of a 16-token block: 0 first, 1 middle, 2 last third of the 64-block prefix."""
    return min(2, block * 3 // (PREFIX // BLOCK))


def stratum_weights(kinds, spans):
    """P(asked) for each ACTIVE span: stratum uniform over the thirds that hold an ACTIVE record, then uniform."""
    blocks = [s // BLOCK for s, _ in spans]
    per_third = [sum(third_of(b) == t for b in blocks) for t in range(3)]
    live = sum(n > 0 for n in per_third)
    return [1 / (live * per_third[third_of(b)]) for b in blocks]


def prompt_version_of(cue=True, markers="default"):
    return f"{VERSION}-qwen3-nonthinking" + ("-code-cue" if cue else "") + ("" if markers == "default" else "-" + markers)


def synthetic_priority(tok, split, index, cue=True, markers="default"):
    """One Task P case: (inputs, labels). Deterministic in (split, index, cue, markers)."""
    if split not in SPLIT_START or not 0 <= index < 1000:
        raise ValueError("Split/index outside the T3 namespace")
    if tok.convert_tokens_to_ids(list("0123456789")) != DIGIT_IDS:
        raise ValueError("Tokenizer is not the pinned Qwen3 tokenizer (digit ids differ)")
    active, archived = MARKERS[markers]
    seed = SPLIT_START[split] + index
    rng = random.Random(f"{VERSION}:{seed}")
    labels = rng.sample(range(100, 1000), N_RECORDS)
    codes = [str(c) for c in rng.sample(range(1000, 10000), N_RECORDS)]
    stratum = STRATA[index % 3]
    for _ in range(1000):  # shuffle until the stratum's third holds an ACTIVE record (almost always the first try)
        kinds = ["active"] * N_ACTIVE + ["archived"] * (N_RECORDS - N_ACTIVE) + ["noise"] * N_NOISE
        rng.shuffle(kinds)
        kinds = ["header"] * HEADER_BLOCKS + kinds
        third = [b for b, k in enumerate(kinds) if k == "active" and third_of(b) == STRATA.index(stratum)]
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
    prompt_version = prompt_version_of(cue, markers)
    askable = [spans[b] for b in sorted(spans) if kinds[b] == "active"]
    case = {"case_id": f"{VERSION}-{seed}", "task_id": TASK_ID, "split": split, "prefix_ids": prefix,
            "query_ids": query, "decode": decode_settings(MAX_NEW_TOKENS),
            "prompt_version": prompt_version, "model_revision": MODEL_REVISION}
    label = {"case_id": case["case_id"], "task_id": TASK_ID, "split": split, "gold_aliases": [codes[target]],
             "evidence_token_span": spans[target_block], "evidence_block": target_block,
             "askable_spans": askable, "askable_weights": stratum_weights(kinds, askable),
             "asked_record": str(labels[target]), "block_kinds": kinds, "position_stratum": stratum,
             "evidence_in_protected_tail": in_protected_tail(spans[target_block]), "article_id": None,
             "context_hash": context_hash(prefix), "prompt_version": prompt_version,
             "target_record_index": target, "generator_seed": seed, "markers": markers}
    return case, label


def score(prediction, aliases, task_id=TASK_ID):
    """Strict four-digit exact match, the same scorer as Task U."""
    if task_id == TASK_ID:
        task_id = "synthetic_code"
    return _score(prediction, aliases, task_id)


def askable_retained(label, kept_positions, weighted=False):
    """Training proxy reward: share of ACTIVE code spans fully retained at the prefix freeze.

    Equal weights by default; ``weighted=True`` uses ``askable_weights``, the probability of each ACTIVE record
    being asked, so the proxy equals the probability that the asked code survives the prefix freeze.
    """
    kept = set(kept_positions)
    spans = label["askable_spans"]
    weights = label["askable_weights"] if weighted else [1 / len(spans)] * len(spans)
    return sum(w for (s, e), w in zip(spans, weights) if all(p in kept for p in range(s, e)))


def _ints(values):
    return isinstance(values, list) and all(type(v) is int and v >= 0 for v in values)


def _digits(ids):
    return "".join(str(DIGIT_IDS.index(i)) for i in ids if i in DIGIT_IDS)


def validate_pair(case, label, allow_final=False, tok=None):
    """Check one Task P pair without trusting the label.

    Without a tokenizer every check uses the token ids directly (the pinned digit ids): the gold code must be the
    digits at the evidence span, the asked record number must be the only digits in the query and the record
    number of the evidence block, and the askable spans must be the code digits of the ACTIVE blocks. With
    ``tok`` the pair is also regenerated from its seed and must match field for field.
    """
    if set(case) != set(CASE_KEYS) or set(label) != set(LABEL_KEYS):
        raise ValueError("Unexpected/missing Task P input or label fields (labels must never be runner inputs)")
    for key in ["case_id", "task_id", "split", "prompt_version"]:
        if case[key] != label[key]:
            raise ValueError("Input/label join mismatch: " + key)
    if case["split"] not in (["train", "validation", "final"] if allow_final else ["train", "validation"]):
        raise ValueError("Final split is closed to training/tuning")
    if case["task_id"] != TASK_ID or case["model_revision"] != MODEL_REVISION:
        raise ValueError("Not a Task P case for the pinned model")
    seed = label["generator_seed"]
    if (type(seed) is not int or not 0 <= seed - SPLIT_START[case["split"]] < 1000
            or case["case_id"] != f"{VERSION}-{seed}"):
        raise ValueError("Case ID, seed and split disagree")
    if label["markers"] not in MARKERS or case["prompt_version"] not in (prompt_version_of(c, label["markers"]) for c in (True, False)):
        raise ValueError("Unknown Task P prompt version")
    if case["decode"] != decode_settings(MAX_NEW_TOKENS):
        raise ValueError("Task P decoding must be greedy with the shared stop tokens and 12 new tokens")
    prefix, query = case["prefix_ids"], case["query_ids"]
    if not _ints(prefix) or len(prefix) != PREFIX:
        raise ValueError("Prefix must be exactly 1,024 token ids")
    if not _ints(query) or not query:
        raise ValueError("Query must be a nonempty list of token ids")
    if context_hash(prefix) != label["context_hash"]:
        raise ValueError("Context hash mismatch")

    kinds = label["block_kinds"]
    if (not isinstance(kinds, list) or len(kinds) != PREFIX // BLOCK or kinds[:HEADER_BLOCKS] != ["header"] * HEADER_BLOCKS
            or sorted(kinds[HEADER_BLOCKS:]) != sorted(["active"] * N_ACTIVE + ["archived"] * (N_RECORDS - N_ACTIVE)
                                                         + ["noise"] * N_NOISE)):
        raise ValueError("Block kinds do not follow the Task P layout")
    spans = label["askable_spans"]
    active = [b for b, k in enumerate(kinds) if k == "active"]
    if (not isinstance(spans, list) or len(spans) != N_ACTIVE
            or any(not _ints(sp) or len(sp) != 2 or sp[1] - sp[0] != 4 for sp in spans)
            or [sp[0] // BLOCK for sp in spans] != active or any((e - 1) // BLOCK != s // BLOCK for s, e in spans)):
        raise ValueError("Askable spans must be the four code digits of each ACTIVE block, in order")
    if any(len(_digits(prefix[s:e])) != 4 for s, e in spans):
        raise ValueError("An askable span is not four digit tokens")
    weights = label["askable_weights"]
    if (not isinstance(weights, list) or len(weights) != N_ACTIVE
            or any(abs(w - x) > 1e-12 for w, x in zip(weights, stratum_weights(kinds, spans)))):
        raise ValueError("Askable weights differ from the stratum rule")

    evidence = label["evidence_token_span"]
    if evidence not in spans:
        raise ValueError("Asked record must be one of the ACTIVE records")
    if label["evidence_block"] != evidence[0] // BLOCK:
        raise ValueError("Evidence block does not hold the evidence span")
    gold = label["gold_aliases"]
    if (not isinstance(gold, list) or len(gold) != 1 or not isinstance(gold[0], str)
            or not re.fullmatch(r"[0-9]{4}", gold[0]) or _digits(prefix[evidence[0]:evidence[1]]) != gold[0]):
        raise ValueError("Gold code is not the code at the evidence span")
    asked = label["asked_record"]
    block = prefix[label["evidence_block"] * BLOCK:evidence[0]]
    if (not isinstance(asked, str) or not re.fullmatch(r"[1-9][0-9]{2}", asked) or _digits(query) != asked
            or _digits(block) != asked):
        raise ValueError("Query, evidence block and asked record number disagree")
    if label["position_stratum"] != STRATA[third_of(label["evidence_block"])]:
        raise ValueError("Position stratum does not match the evidence block")
    if label["evidence_in_protected_tail"] != in_protected_tail(evidence):
        raise ValueError("Protected-tail flag is wrong")

    if tok is not None:
        cue = case["prompt_version"] == prompt_version_of(True, label["markers"])
        regenerated = synthetic_priority(tok, case["split"], seed - SPLIT_START[case["split"]], cue, label["markers"])
        if regenerated != (case, label):
            raise ValueError("Pair does not replay from its seed")
    return case, label
