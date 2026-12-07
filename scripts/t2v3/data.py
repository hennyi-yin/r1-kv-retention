"""T3's content-addressed Task P bank, or the author's generated Task U control."""
import json
from pathlib import Path

from t2.protocol import digest
from t2v2.training import file_hash
from t3.common import read_jsonl, tokenizer_identity
from .task_adapter import make_case, validate_reward_pair

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / 'artifacts' / 't3_taskp'


def data_provenance(config):
    if config['stage'] == 'cpu':
        return {'origin': 'generated_CPU_scope_NOT_LLM'}
    if config['task_id'] != 'synthetic_priority':
        return {'origin': 'generated_author_TaskU_32_records'}
    decision = json.loads((ART / 'decisions.json').read_text(encoding='utf-8'))
    files = [ART / 'decisions.json']
    for split in ['train', 'validation']:
        files.extend(ART / 'data' / split / decision['prompt_version'] / n
                     for n in ['inputs.jsonl.gz', 'labels.jsonl.gz', 'manifest.json'])
    return {'origin': 'T3_TaskP_published_bank',
            'files': {p.relative_to(ROOT).as_posix(): file_hash(p) for p in files}}


def published_split(tokenizer, split, count):
    decision = json.loads((ART / 'decisions.json').read_text(encoding='utf-8'))
    folder = ART / 'data' / split / decision['prompt_version']
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    cases = read_jsonl(folder / 'inputs.jsonl.gz')
    labels = read_jsonl(folder / 'labels.jsonl.gz')
    if (manifest['inputs_hash'] != 'sha256:' + digest(cases)
            or manifest['labels_hash'] != 'sha256:' + digest(labels)
            or manifest['cases'] != len(cases) or len(cases) != len(labels)
            or manifest['case_ids'] != [c['case_id'] for c in cases]):
        raise ValueError('T3 Task P data/manifest hash or count mismatch')
    if manifest.get('tokenizer') != tokenizer_identity(tokenizer):
        raise ValueError('Tokenizer differs from the T3 Task P manifest')
    if manifest['sources']['scripts/t2v3/tasks.py'] != file_hash(ROOT / 'scripts/t2v3/tasks.py'):
        raise ValueError('T3 Task P generator differs from the published bank')
    if count > len(cases):
        raise ValueError('Requested bank exceeds the published T3 split')
    pairs = list(zip(cases, labels))
    for case, label in pairs:
        if case['split'] != split or case['prompt_version'] != decision['prompt_version']:
            raise ValueError('Published Task P split/prompt mismatch')
        validate_reward_pair(case, label, tokenizer=tokenizer)
    return pairs[:count]


def make_bank(tokenizer, config):
    if config['task_id'] == 'synthetic_priority' and config['stage'] != 'cpu':
        bank = published_split(tokenizer, 'train', config['train_pool_size'])
        validation = published_split(tokenizer, 'validation', config['validation_cases'])
    else:
        bank = [make_case(tokenizer, config['task_id'], 'train', i) for i in range(config['train_pool_size'])]
        validation = [make_case(tokenizer, config['task_id'], 'validation', i) for i in range(config['validation_cases'])]
    hashes = set()
    for case, label in bank + validation:
        validate_reward_pair(case, label, tokenizer=tokenizer)
        if label['context_hash'] in hashes:
            raise ValueError('Duplicate context across training and validation bank')
        hashes.add(label['context_hash'])
    return bank, validation, digest({'train': bank, 'validation': validation})
