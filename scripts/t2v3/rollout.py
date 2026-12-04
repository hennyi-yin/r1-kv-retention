"""Check the prefix boundary before a row can contribute a reward or validation score."""
from t2v2.contract import plan
from t3.common import context_hash


def validate_row(row, case, schedule, method='rl', training=False):
    for key, expected in [('case_id', case['case_id']), ('task_id', case['task_id']),
                          ('split', case['split']), ('schedule_id', schedule), ('method_id', method),
                          ('status', 'ok'), ('context_hash', context_hash(case['prefix_ids']))]:
        if row.get(key) != expected:
            raise ValueError('Rollout identity mismatch: ' + key)
    kept, dropped = row.get('prefix_kept_positions'), row.get('prefix_deleted_positions')
    if not isinstance(kept, list) or not isinstance(dropped, list):
        raise ValueError('Explicit kept/deleted prefix positions required')
    for values in [kept, dropped]:
        if any(type(v) is not int or v < 0 for v in values) or values != sorted(set(values)):
            raise ValueError('Invalid or duplicate prefix positions')
    if set(kept) & set(dropped) or set(kept) | set(dropped) != set(range(len(case['prefix_ids']))):
        raise ValueError('Kept/deleted positions do not partition the prefix')
    if row.get('no_resurrection') is not True or row.get('resident_tokens_at_query') != len(kept):
        raise ValueError('Invalid prefix-freeze occupancy')
    n = len(case['prefix_ids'])
    if not (set(range(min(8,n))) | set(range(max(0,n-48),n))).issubset(kept):
        raise ValueError('Protected sink/recent prefix positions were deleted')
    for key in ['query_policy_calls', 'query_evictions']:
        if type(row.get(key)) is not int or row[key] != 0:
            raise ValueError('Policy or eviction after prefix freeze')
    if method != 'full_cache':
        expected = plan(len(case['prefix_ids']), schedule)
        trace = row.get('prefix_trace', [])
        if len(trace) != len(expected):
            raise ValueError('Incomplete prefix trace')
        for actual, step in zip(trace, expected):
            if (any(actual.get(k) != step[k] for k in ['start', 'end', 'capacity'])
                    or actual.get('chunk_tokens') != step['end'] - step['start']
                    or not 0 <= actual['resident_tokens_after_append'] <= step['capacity']
                    or not 0 <= actual['resident_tokens_before_append'] <= step['capacity']):
                raise ValueError('Schedule or resident capacity mismatch')
        if len(kept) > expected[-1]['capacity']:
            raise ValueError('Prefix capacity exceeded')
    elif len(kept)!=len(case['prefix_ids']) or dropped:
        raise ValueError('Full cache must keep the entire prefix')
    if training:
        if (row.get('generation_skipped') is not True or row.get('prediction_raw') is not None
                or row.get('generated_tokens') != 0 or row.get('generated_tokens_written_to_kv') != 0
                or any(e.get('phase') != 'prefix' for e in row.get('action_events', []))):
            raise ValueError('Proxy training must stop at prefix freeze without generation')
    elif row.get('generation_skipped') is not False or not isinstance(row.get('prediction_raw'), str):
        raise ValueError('Validation must generate a real answer, never select on proxy reward')
    elif (type(row.get('generated_tokens')) is not int or not 1<=row['generated_tokens']<=case['decode']['max_new_tokens']
          or type(row.get('generated_tokens_written_to_kv')) is not int
          or not 0<=row['generated_tokens_written_to_kv']<=row['generated_tokens']):
        raise ValueError('Invalid generated-token accounting')
    return row
