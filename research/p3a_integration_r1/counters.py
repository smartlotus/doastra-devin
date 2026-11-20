"""Read-only reconciliation of every native field; direct and tx charges disjoint."""
import json
from .transactions import read_history

TX_KEYS = {'live_controls', 'live_physics', 'replay_controls', 'replay_physics',
           'trial_controls', 'trial_physics', 'candidates', 'candidate_restores'}
DIRECT_KEYS = {'replay_initial_restores', 'engineering_restores', 'scientific_reset',
               'replay_reset', 'engineering_reset', 'model_constructors',
               'data_constructors', 'renderer_constructors', 'renders', 'forward_calls',
               'sweeps', 'teacher_calls', 'neural_calls', 'optimizer_updates'}


def counts(value, keys):
    if type(value) is not dict or set(value) != set(keys) or any(type(v) is not int or v < 0 for v in value.values()):
        raise ValueError('Counter shape/type differs')


def reconcile(used, summary, rows, direct_rows, caps):
    keys = TX_KEYS | DIRECT_KEYS
    counts(caps, keys)
    counts(used, keys)
    if summary.get('schema') != 'p3a-call-ledger-r1' or summary.get('caps') != caps or summary.get('pending') is not None or summary.get('failed') is not False:
        raise ValueError('Missing/incomplete native transaction summary')
    charged, confirmed = {k: 0 for k in keys}, {k: 0 for k in keys}
    for expected_id, row in enumerate(rows, 1):
        if row.get('id') != expected_id or row.get('status') != 'COMPLETE_CONFIRMED':
            raise ValueError('Transaction ordering or terminal status')
        reserved, actual = row['reserved'], row['confirmed']
        if not reserved or not set(reserved) <= TX_KEYS or set(reserved) != set(actual):
            raise ValueError('Native transaction partition differs')
        counts(reserved, reserved)
        counts(actual, reserved)
        if actual != reserved or row.get('unknown') != {k: 0 for k in reserved}:
            raise ValueError('Unconfirmed native allowance')
        for key, value in reserved.items():
            charged[key] += value
            confirmed[key] += actual[key]
    if summary['next_transaction_id'] != len(rows)+1 or summary['last_committed_transaction_id'] != len(rows):
        raise ValueError('Transaction cursor differs')
    if summary['charged'] != charged or summary['confirmed'] != confirmed:
        raise ValueError('Incremental summaries differ from full recomputation')
    direct = {k: 0 for k in DIRECT_KEYS}
    for row in direct_rows:
        if set(row) != {'key', 'count'} or row['key'] not in DIRECT_KEYS or type(row['count']) is not int or row['count'] < 0:
            raise ValueError('Direct charge overlaps transaction or is malformed')
        direct[row['key']] += row['count']
    for k in keys:
        expected = charged[k] if k in TX_KEYS else direct[k]
        if used[k] != expected or used[k] > caps[k]:
            raise ValueError('Native counter drift: ' + k)
    return dict(transaction_fields=sorted(TX_KEYS), direct_fields=sorted(DIRECT_KEYS), fields_checked=len(keys))


def full_counter_audit(c, b, folder, budget):
    summary, rows = read_history(folder/'native_transactions')
    direct_path = folder/'DIRECT_CHARGES.jsonl'
    direct = [json.loads(line) for line in direct_path.read_text(encoding='utf8').splitlines()]
    return reconcile(budget['used'], summary, rows, direct, c['collection_native_caps'])
