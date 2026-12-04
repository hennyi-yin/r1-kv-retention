"""Durable update commits using the T1 atomic-JSON convention and an exclusive run lock."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import time

import torch
from t1.queue import write_atomic
from t2.protocol import digest
from t2v2.training import file_hash

TRAINER_VERSION = 'group-loo-prefix-v3.1'
JOURNAL_VERSION = 't2v3-update-journal-v1'
REQUIRED_ARTIFACTS = {
    'initial.pt', 'best.pt', 'final.pt', 'journal.json', 'config.json', 'case_bank.json',
    'episodes.jsonl', 'groups.jsonl', 'learning.jsonl', 'validation.jsonl', 'integrity.json',
}


@contextmanager
def run_lock(output, resume):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=resume)
    lock = output / 'training.lock'
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as error:
        raise RuntimeError('Training locked; verify the previous process stopped before removing a stale lock') from error
    try:
        with os.fdopen(fd, 'w') as handle:
            handle.write(str(os.getpid()))
            handle.flush()
            os.fsync(handle.fileno())
        yield output
    finally:
        lock.unlink(missing_ok=True)


def save_checkpoint(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('wb') as handle:
        torch.save(data, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def initialize(output, identity):
    journal = {'schema': JOURNAL_VERSION, 'identity_sha256': digest(identity),
               'initial_sha256': file_hash(Path(output) / 'initial.pt'), 'updates': []}
    write_atomic(Path(output) / 'journal.json', journal)
    return journal


def verify_journal(output, identity):
    output = Path(output)
    path = output / 'journal.json'
    if not path.is_file():
        raise ValueError('Missing committed journal; use a fresh directory for an interrupted initial setup')
    journal = json.loads(path.read_text(encoding='utf-8'))
    if (set(journal) != {'schema', 'identity_sha256', 'initial_sha256', 'updates'}
            or journal['schema'] != JOURNAL_VERSION or journal['identity_sha256'] != digest(identity)):
        raise ValueError('Journal provenance mismatch')
    if file_hash(output / 'initial.pt') != journal['initial_sha256']:
        raise ValueError('Initial checkpoint hash mismatch')
    entries = journal['updates']
    if not isinstance(entries, list) or len(entries) > identity['config']['updates']:
        raise ValueError('Invalid committed update count')
    for update, entry in enumerate(entries, 1):
        if set(entry) != {'update', 'sha256'} or type(entry['update']) is not int or entry['update'] != update:
            raise ValueError('Non-contiguous update commits')
        if file_hash(output / 'updates' / f'u{update:06d}.pt') != entry['sha256']:
            raise ValueError(f'Committed update hash mismatch: {update}')
    return journal


def quarantine_uncommitted(output, journal):
    """A PT rename before a failed journal commit is an orphan, never a committed update."""
    output = Path(output)
    expected = {f'u{i:06d}.pt' for i in range(1, len(journal['updates']) + 1)}
    orphans = [p for p in (output / 'updates').glob('u*.pt') if p.name not in expected]
    if orphans:
        destination = output / 'recovery_orphans' / str(time.time_ns())
        destination.mkdir(parents=True)
        for path in orphans:
            os.replace(path, destination / path.name)
    return len(orphans)


def commit_update(output, journal, update, payload):
    if update != len(journal['updates']) + 1:
        raise ValueError('Updates must commit once in order')
    output = Path(output)
    path = output / 'updates' / f'u{update:06d}.pt'
    save_checkpoint(path, payload)
    candidate = {**journal, 'updates': journal['updates'] + [{'update': update, 'sha256': file_hash(path)}]}
    write_atomic(output / 'journal.json', candidate)  # this atomic replace is the commit point
    journal.update(candidate)


def artifact_hashes(output, journal):
    output = Path(output)
    names = REQUIRED_ARTIFACTS | {f'updates/u{i:06d}.pt' for i in range(1, len(journal['updates']) + 1)}
    return {name: file_hash(output / name) for name in sorted(names)}


def verify_artifacts(output, manifest=None):
    output = Path(output)
    if manifest is None:
        manifest = json.loads((output / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('trainer_version') != TRAINER_VERSION or manifest.get('status') != 'complete':
        raise ValueError('A complete current-trainer run is required')
    hashes = manifest.get('artifact_sha256', {})
    count = manifest.get('completed_updates')
    if type(count) is not int or count < 1 or count != manifest['config']['updates']:
        raise ValueError('Incomplete run update count')
    required = REQUIRED_ARTIFACTS | {f'updates/u{i:06d}.pt' for i in range(1, count + 1)}
    if not required.issubset(hashes):
        raise ValueError('Required artifact hashes missing')
    for name, sha in hashes.items():
        path = (output / name).resolve()
        if (not path.is_relative_to(output.resolve()) or not re.fullmatch(r'[0-9a-f]{64}', sha)
                or file_hash(path) != sha):
            raise ValueError('Artifact hash mismatch: ' + name)
    integrity = json.loads((output / 'integrity.json').read_text(encoding='utf-8'))
    if not integrity.get('pass'):
        raise ValueError('Run integrity did not pass')
    return integrity
