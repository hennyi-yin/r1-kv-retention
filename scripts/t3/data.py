"""Reproducible T3 task splits: synthetic code retrieval and SQuAD v1.1 QA.

Every case is rendered as one complete Qwen3 non-thinking chat prompt and
tokenized jointly. The token sequence is then cut at the question boundary:
``prefix_ids`` (exactly 1,024 tokens, streamed with eviction) and ``query_ids``
(revealed after the prefix freeze). ``prefix_ids + query_ids`` always equals the
tokenization of the full rendered prompt.

Inputs never contain labels. Labels hold gold aliases and evidence metadata for
scoring and offline analysis only.
"""

import json
import random
from pathlib import Path

from .common import (HISTORICAL_PILOT_SEEDS, MODEL_REVISION, PREFIX_TOKENS, RECENT_WINDOW,
                     SPLIT_SEED_START, context_hash, sha256_file, sha256_text)
from .scoring import normalize_answer

SYN_VERSION = "syn-v1"
SYN_RECORDS = 47
SYN_DECODE = 12
QA_DECODE = 32
QA_MAX_ALIAS_TOKENS = QA_DECODE - 1
QA_MAX_ANSWER_PARAGRAPH_TOKENS = 512
STRATA = ["first", "middle", "last"]
STOP_TOKEN_IDS = [151643, 151645]  # <|endoftext|>, <|im_end|> (pinned generation_config)

SQUAD_FILE = "squad-dev-v1.1.json"
SQUAD_SHA256 = "95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9"
SQUAD_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json"

SYN_INSTRUCTION = ("Read the records below. Later you will be asked for the stored code of one record. "
                   "Answer with only its four digits.\n")
QA_INSTRUCTION = ("Read the passages below. Later you will be asked one question about them. "
                  "Answer with a short phrase taken from the passages.\n")
CLOSED_BOOK_INSTRUCTION = "Answer the question with a short phrase. Do not explain.\n"
QUESTION_MARKER = "\n\nQuestion: "

PROMPTS = {
    # prompt_version: (task, answer cue appended after the assistant header)
    "syn-v1-qwen3-nonthinking-codecue": ("synthetic_code", "Code:"),
    "syn-v1-qwen3-nonthinking-plain": ("synthetic_code", ""),
    "qa-v1-qwen3-nonthinking-answercue": ("squad_qa", "Answer:"),
    "qa-v1-qwen3-nonthinking-plain": ("squad_qa", ""),
}
CLOSED_BOOK_PROMPTS = {
    "qa-v1-qwen3-nonthinking-answercue": "qa-closedbook-v1-qwen3-nonthinking-answercue",
    "qa-v1-qwen3-nonthinking-plain": "qa-closedbook-v1-qwen3-nonthinking-plain",
}


# ---------------------------------------------------------------- rendering

def render(tok, document, question, cue):
    """Render the full chat prompt and split it at the question boundary.

    Returns prefix ids, query ids, rendered text and prefix token char offsets.
    Raises if the jointly tokenized prompt cannot be cut cleanly.
    """
    content = document + QUESTION_MARKER + question
    text = tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False) + cue
    if "<think>\n\n</think>\n\n" not in text:
        raise ValueError("Pinned chat template no longer renders non-thinking mode")
    marker = text.rindex(QUESTION_MARKER)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]
    cut = next(i for i, (_, end) in enumerate(offsets) if end > marker)
    if any(end > marker for _, end in offsets[:cut]) or offsets[cut][0] < marker - 2:
        raise ValueError("Question boundary is not a clean token boundary")
    if ids != tok.encode(text, add_special_tokens=False):
        raise ValueError("Offset tokenization differs from plain tokenization")
    return ids[:cut], ids[cut:], text, offsets[:cut]


def fit_prefix(tok, build, question, cue, target=PREFIX_TOKENS):
    """Adjust neutral padding (`` .`` tokens) until the prefix has exactly ``target`` tokens."""
    pad = 0
    for _ in range(64):
        document = build(pad)
        prefix, query, text, offsets = render(tok, document, question, cue)
        if len(prefix) == target:
            return pad, document, prefix, query, text, offsets
        if len(prefix) > target and pad == 0:
            raise ValueError("Content exceeds the declared prefix length without padding")
        pad = max(0, pad + target - len(prefix))
    raise ValueError("Padding did not converge to the exact prefix length")


def padding_text(count):
    return (" ." * count + "\n") if count else ""


def token_span(offsets, begin, end):
    span = [i for i, (a, b) in enumerate(offsets) if b > begin and a < end]
    if not span:
        raise ValueError("Evidence is not inside the prefix")
    return [span[0], span[-1] + 1]


def decode_settings(max_new_tokens):
    return {"strategy": "greedy", "max_new_tokens": max_new_tokens, "stop_token_ids": list(STOP_TOKEN_IDS)}


def in_protected_tail(span, prefix_len=PREFIX_TOKENS):
    """True if any evidence token lies in a 16-token block touched by the final 48-position window."""
    first_protected_block = (prefix_len - RECENT_WINDOW) // 16
    return (span[1] - 1) // 16 >= first_protected_block


# ---------------------------------------------------------------- synthetic

def synthetic_case(tok, split, index, prompt_version):
    task, cue = PROMPTS[prompt_version]
    if task != "synthetic_code" or split not in SPLIT_SEED_START or not 0 <= index < 1000:
        raise ValueError("Invalid synthetic request")
    seed = SPLIT_SEED_START[split] + index
    rng = random.Random(f"{SYN_VERSION}:{seed}")
    labels = rng.sample(range(100, 1000), SYN_RECORDS)
    codes = rng.sample(range(1000, 10000), SYN_RECORDS)
    records = [f"Record {k}: the stored code is {v}. This record is confirmed.\n" for k, v in zip(labels, codes)]
    # The context is complete before the target is drawn; strata are balanced by case order.
    stratum = STRATA[index % 3]
    third = SYN_RECORDS / 3
    lo, hi = round(third * STRATA.index(stratum)), round(third * (STRATA.index(stratum) + 1))
    target = rng.randrange(lo, hi)
    question = f"What is the stored code for Record {labels[target]}? Answer with only the four digits."

    def build(pad):
        return SYN_INSTRUCTION + padding_text(pad) + "".join(records).rstrip("\n")

    pad, document, prefix, query, text, offsets = fit_prefix(tok, build, question, cue)
    gold = str(codes[target])
    rec_start = text.index(records[target].rstrip("\n"))
    begin = text.index(gold, rec_start)
    span = token_span(offsets, begin, begin + len(gold))
    case_id = f"{SYN_VERSION}-{seed}"
    case = {"case_id": case_id, "task_id": "synthetic_code", "split": split,
            "prefix_ids": prefix, "query_ids": query, "decode": decode_settings(SYN_DECODE),
            "prompt_version": prompt_version}
    label = {"case_id": case_id, "task_id": "synthetic_code", "split": split,
             "gold_aliases": [gold], "evidence_token_span": span, "position_stratum": stratum,
             "article_id": None, "context_hash": context_hash(prefix), "prompt_version": prompt_version,
             "generator_seed": seed, "target_record_index": target, "record_count": SYN_RECORDS,
             "padding_tokens": pad, "evidence_in_protected_tail": in_protected_tail(span),
             "record_set_hash": "sha256:" + sha256_text(json.dumps(sorted(zip(labels, codes))))}
    return case, label


def synthetic_split(tok, split, count, prompt_version):
    if count % 3 and split != "train":  # the 256-case training pool is balanced 86/85/85
        raise ValueError("Synthetic validation/final sizes must balance three position strata")
    pairs = [synthetic_case(tok, split, i, prompt_version) for i in range(count)]
    return [p[0] for p in pairs], [p[1] for p in pairs]


def historical_pilot_hashes(tok):
    """Prefix hashes and record sets of the pilot's diagnostic and training seeds."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from r1_feasibility import make_episode
    hashes, records = set(), set()
    for seed in HISTORICAL_PILOT_SEEDS:
        prefix, _, _, _ = make_episode(tok, seed)
        hashes.add(context_hash(prefix))
        rng = random.Random(seed)
        labels, values = rng.sample(range(100, 999), 32), rng.sample(range(1000, 9999), 32)
        records.add("sha256:" + sha256_text(json.dumps(sorted(zip(labels, values)))))
    return hashes, records


# ---------------------------------------------------------------- SQuAD v1.1

def load_squad(path):
    path = Path(path)
    if sha256_file(path) != SQUAD_SHA256:
        raise ValueError(f"{path} does not match the official dev-v1.1.json checksum")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("version") != "1.1" or len(data["data"]) != 48:
        raise ValueError("Unexpected SQuAD dev file")
    return data["data"]


def article_split(articles):
    """Order the 48 titles by SHA-256 of ``r1-squad-v1:<title>``; first 24 validation, rest final."""
    order = sorted((sha256_text(f"r1-squad-v1:{a['title']}"), a["title"]) for a in articles)
    titles = [t for _, t in order]
    return {"validation": titles[:24], "final": titles[24:]}


def _contains(haystack_norm, needle_norm):
    return bool(needle_norm) and f" {needle_norm} " in f" {haystack_norm} "


def squad_split(tok, articles, split, per_article, prompt_version):
    task, cue = PROMPTS[prompt_version]
    if task != "squad_qa":
        raise ValueError("QA prompt required")
    titles = article_split(articles)[split]
    by_title = {a["title"]: a for a in articles}
    pool = []  # distractor paragraphs from the same split, in source order
    for title in titles:
        for p_index, para in enumerate(by_title[title]["paragraphs"]):
            pool.append({"title": title, "p_index": p_index, "text": para["context"].strip(),
                         "norm": normalize_answer(para["context"]),
                         "tokens": len(tok.encode("Passage 1: " + para["context"].strip() + "\n\n", add_special_tokens=False))})
    cases, labels, report = [], [], {"split": split, "articles": len(titles), "per_article_quota": per_article,
                                     "shortfalls": {}, "ineligible": {}}
    case_order = 0
    for title in titles:
        candidates = []
        for p_index, para in enumerate(by_title[title]["paragraphs"]):
            for qa in para["qas"]:
                candidates.append((qa["id"], p_index, para, qa))
        candidates.sort(key=lambda c: c[0])
        chosen, used_paragraphs, reasons = [], set(), {}
        for allow_reuse in (False, True):
            for qid, p_index, para, qa in candidates:
                if len(chosen) == per_article:
                    break
                if any(c[0] == qid for c in chosen) or (not allow_reuse and p_index in used_paragraphs):
                    continue
                try:
                    built = _squad_case(tok, title, p_index, para, qa, pool, split, case_order + len(chosen), prompt_version, cue)
                except ValueError as error:
                    reasons[str(error)] = reasons.get(str(error), 0) + 1
                    continue
                chosen.append((qid, built))
                used_paragraphs.add(p_index)
        if len(chosen) < per_article:
            report["shortfalls"][title] = per_article - len(chosen)
        report["ineligible"][title] = reasons
        for _, (case, label) in chosen:
            cases.append(case)
            labels.append(label)
        case_order += len(chosen)
    report["cases"] = len(cases)
    return cases, labels, report


PLACEMENTS = ["first", "middle", "last"]


def _squad_case(tok, title, p_index, para, qa, pool, split, order, prompt_version, cue):
    question = qa["question"].strip() + "\nAnswer with only the short phrase."
    aliases, seen = [], set()
    for ans in qa["answers"]:
        text = ans["text"].strip()
        if text and text not in seen:
            seen.add(text)
            aliases.append(text)
    fitting = [a for a in aliases if normalize_answer(a) and len(tok.encode(" " + a, add_special_tokens=False)) <= QA_MAX_ALIAS_TOKENS]
    if not fitting:
        raise ValueError("no_alias_within_answer_limit")
    context = para["context"].strip()
    lead = len(para["context"]) - len(para["context"].lstrip())
    primary = qa["answers"][0]
    a_begin = primary["answer_start"] - lead
    if context[a_begin:a_begin + len(primary["text"])] != primary["text"]:
        raise ValueError("answer_offset_mismatch")
    answer_tokens = len(tok.encode("Passage 1: " + context + "\n\n", add_special_tokens=False))
    if answer_tokens > QA_MAX_ANSWER_PARAGRAPH_TOKENS:
        raise ValueError("answer_paragraph_too_long")
    norm_aliases = [normalize_answer(a) for a in aliases if normalize_answer(a)]
    case_id = f"squad11-v1-{qa['id']}"
    rng = random.Random(f"r1-squad-v1:distractors:{case_id}")
    order_pool = [p for p in pool if p["title"] != title]
    rng.shuffle(order_pool)
    budget = PREFIX_TOKENS - answer_tokens - 60  # instruction, template and padding headroom
    distractors = []
    for p in order_pool:
        if p["tokens"] > budget:
            continue
        if any(_contains(p["norm"], a) for a in norm_aliases):
            continue
        distractors.append(p)
        budget -= p["tokens"]
    if len(distractors) < 2:
        raise ValueError("too_few_distractors")
    # Distractors keep source order (split article order, then paragraph order).
    rank = {(p["title"], p["p_index"]): i for i, p in enumerate(pool)}
    distractors.sort(key=lambda p: rank[(p["title"], p["p_index"])])
    placement = PLACEMENTS[order % 3]
    slot = {"first": 0, "middle": (len(distractors) + 1) // 2, "last": len(distractors)}[placement]
    passages = [p["text"] for p in distractors]
    passages.insert(slot, context)

    def build(pad):
        body = "\n\n".join(f"Passage {i + 1}: {t}" for i, t in enumerate(passages))
        return QA_INSTRUCTION + padding_text(pad) + body

    pad, document, prefix, query, text, offsets = fit_prefix(tok, build, question, cue)
    header = f"Passage {slot + 1}: "
    p_begin = text.index(header + context) + len(header)
    span = token_span(offsets, p_begin + a_begin, p_begin + a_begin + len(primary["text"]))
    occurrences = sum(f" {a} " in f" {normalize_answer(context)} " for a in set(norm_aliases))
    case = {"case_id": case_id, "task_id": "squad_qa", "split": split, "prefix_ids": prefix,
            "query_ids": query, "decode": decode_settings(QA_DECODE), "prompt_version": prompt_version}
    label = {"case_id": case_id, "task_id": "squad_qa", "split": split, "gold_aliases": aliases,
             "evidence_token_span": span, "position_stratum": None, "article_id": title,
             "context_hash": context_hash(prefix), "prompt_version": prompt_version,
             "source_question_id": qa["id"], "source_paragraph_index": p_index,
             "passage_placement": placement, "passage_count": len(passages),
             "distractor_sources": [[p["title"], p["p_index"]] for p in distractors],
             "padding_tokens": pad, "aliases_within_answer_limit": fitting,
             "normalized_alias_occurrences_in_answer_passage": occurrences,
             "evidence_in_protected_tail": in_protected_tail(span), "question_text": qa["question"].strip()}
    return case, label


def closed_book_case(tok, label, prompt_version):
    """Question-only control: same model, answer format, cue, decoding and scorer."""
    cb_version = CLOSED_BOOK_PROMPTS[prompt_version]
    _, cue = PROMPTS[prompt_version]
    question = label["question_text"] + "\nAnswer with only the short phrase."
    prefix, query, _, _ = render(tok, CLOSED_BOOK_INSTRUCTION.rstrip("\n"), question, cue)
    return {"case_id": label["case_id"], "task_id": "squad_qa", "split": label["split"],
            "prefix_ids": prefix, "query_ids": query, "decode": decode_settings(QA_DECODE),
            "prompt_version": cb_version}


# ---------------------------------------------------------------- validation of artifacts

def validate_pair(case, label, prefix_tokens=PREFIX_TOKENS):
    for key in ("case_id", "task_id", "split", "prompt_version"):
        if case[key] != label[key]:
            raise ValueError(f"Input/label join mismatch on {key}: {case['case_id']}")
    if len(case["prefix_ids"]) != prefix_tokens or not case["query_ids"]:
        raise ValueError(f"Prefix length or empty query: {case['case_id']}")
    if context_hash(case["prefix_ids"]) != label["context_hash"]:
        raise ValueError(f"Context hash mismatch: {case['case_id']}")
    a, b = label["evidence_token_span"]
    if not 0 <= a < b <= prefix_tokens:
        raise ValueError(f"Evidence outside prefix: {case['case_id']}")
    forbidden = {"gold_aliases", "evidence_token_span", "position_stratum", "article_id", "askable_spans", "block_kinds", "evidence_block"}
    if forbidden & set(case):
        raise ValueError("Labels leaked into runner input")


def manifest(cases, labels, name, extra=None):
    return {"manifest_id": name, "model_revision": MODEL_REVISION, "cases": len(cases),
            "prompt_versions": sorted({c["prompt_version"] for c in cases}),
            "case_ids": [c["case_id"] for c in cases],
            "context_hashes": {l["case_id"]: l["context_hash"] for l in labels},
            "inputs_hash": "sha256:" + sha256_text(json.dumps(cases, separators=(",", ":"), sort_keys=True)),
            "labels_hash": "sha256:" + sha256_text(json.dumps(labels, separators=(",", ":"), sort_keys=True)),
            **(extra or {})}
