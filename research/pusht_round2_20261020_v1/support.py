"""Compact JSON transaction evidence and bounded per-episode accounting."""
from pathlib import Path
import copy
import hashlib
import json
import os
import shutil
import time

TX_KEYS = {'live_controls', 'live_physics', 'replay_controls', 'replay_physics',
           'trial_controls', 'trial_physics', 'candidates', 'candidate_restores'}
DIRECT_KEYS = {'replay_initial_restores', 'engineering_restores', 'scientific_reset',
               'replay_reset', 'engineering_reset', 'model_constructors',
               'data_constructors', 'renderer_constructors', 'renders', 'forward_calls',
               'sweeps', 'teacher_calls', 'neural_calls', 'optimizer_updates'}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value, replace=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, indent=2, allow_nan=False)+'\n').encode()
    if not replace:
        with path.open('xb') as stream:
            stream.write(payload); stream.flush(); os.fsync(stream.fileno())
    else:
        temporary = path.with_name('.'+path.name+'.tmp')
        with temporary.open('xb') as stream:
            stream.write(payload); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)


def append(path, row):
    with Path(path).open('ab') as stream:
        stream.write((json.dumps(row, separators=(',', ':'), allow_nan=False)+'\n').encode())
        stream.flush(); os.fsync(stream.fileno())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''): digest.update(block)
    return digest.hexdigest()


def caps():
    result = {key: 0 for key in TX_KEYS | DIRECT_KEYS}
    result.update(live_controls=1000, live_physics=50000, replay_controls=1000,
                  replay_physics=50000, trial_controls=25000, trial_physics=1250000,
                  candidates=1200, candidate_restores=1200, scientific_reset=1,
                  replay_reset=1, replay_initial_restores=1, model_constructors=1,
                  data_constructors=2, renderer_constructors=1, renders=2002,
                  forward_calls=2, sweeps=25)
    return result


class Closed(RuntimeError):
    pass


class NativeBudget:
    """Reservation and confirmation API matching the audited R1 native world."""
    def __init__(self, run, config, wall_s, stop_paths):
        self.run = Path(run); self.run.mkdir(parents=True, exist_ok=False)
        self.c = config; self.limits = caps(); self.used = dict.fromkeys(self.limits, 0)
        self.confirmed = dict.fromkeys(self.limits, 0)
        self.completed_physics = dict(live=0, trial=0, replay=0)
        self.pending = None; self.trial_pending = None; self.unit_trial = 0
        self.started = time.monotonic(); self.wall_s = wall_s; self.stop_paths = stop_paths
        self.sequence = 0; self.packet_bytes = 0
        self.persist()

    def tick(self):
        if time.monotonic()-self.started >= self.wall_s: raise Closed('UNIT_TIME_CAP')
        # Native work is not replayable. STOP requests pause at the episode
        # boundary; a hard safety/time interruption makes the opened root UNKNOWN.
        if shutil.disk_usage(self.run).free < 8*1024**3: raise Closed('DISK_FLOOR')

    def persist(self):
        write(self.run/'NATIVE_BUDGET.json', dict(schema='pusht-json-ledger-r2',
              caps=self.limits, charged=self.used, confirmed=self.confirmed,
              pending=self.pending, completed_physics=self.completed_physics,
              transactions=self.sequence, elapsed_s=time.monotonic()-self.started,
              packet_bytes=self.packet_bytes), replace=True)

    def begin_unit(self, key):
        if self.pending is not None: raise Closed('UNRESOLVED_TRANSACTION')
        self.unit_key = key

    def charge(self, key, count=1):
        if key not in DIRECT_KEYS or type(count) is not int or count < 0: raise ValueError('Direct counter')
        self.tick()
        if self.used[key]+count > self.limits[key]: raise Closed('NATIVE_CAP:'+key)
        self.used[key] += count
        append(self.run/'DIRECT_CHARGES.jsonl', dict(key=key, count=count))
        self.persist()

    def reserve(self, **counts):
        self.tick()
        if self.pending is not None: raise Closed('PENDING_NATIVE_UNKNOWN')
        if not counts or not set(counts) <= TX_KEYS: raise ValueError('Transaction keys')
        if any(type(n) is not int or n < 0 or self.used[k]+n > self.limits[k] for k,n in counts.items()):
            raise Closed('NATIVE_TRANSACTION_CAP')
        self.sequence += 1
        self.pending = dict(id=self.sequence, reserved=dict(counts), confirmed=dict.fromkeys(counts, 0))
        for key,count in counts.items(): self.used[key] += count
        # The durable pending record is written BEFORE the native operation.
        self.persist()

    def confirm_call(self, key, count=1):
        if (self.pending is None or key not in self.pending['reserved'] or type(count) is not int
                or count < 0 or self.pending['confirmed'][key]+count > self.pending['reserved'][key]):
            raise ValueError('Actual call exceeds reservation')
        self.pending['confirmed'][key] += count

    def commit(self, counts):
        if self.pending is None or self.pending['reserved'] != counts or self.pending['confirmed'] != counts:
            raise ValueError('Actual native confirmations differ')
        row = copy.deepcopy(self.pending); row['status'] = 'COMPLETE_CONFIRMED'
        append(self.run/'TRANSACTIONS.jsonl', row)
        for key,count in counts.items(): self.confirmed[key] += count
        self.pending = None; self.persist()

    def begin_trial(self, key, length):
        if self.trial_pending is not None or not 1 <= length <= 429: raise ValueError('Trial identity')
        if self.unit_trial+length > 25000: raise Closed('PER_UNIT_TRIAL_CAP')
        self.reserve(candidates=1, candidate_restores=1, trial_controls=length, trial_physics=length*50)
        self.unit_trial += length
        self.trial_pending = dict(start=self.completed_physics['trial'], length=length)

    def finish_trial(self):
        p = self.trial_pending
        if p is None or self.completed_physics['trial']-p['start'] != p['length']*50:
            raise ValueError('Actual trial physics count differs')
        self.commit(dict(candidates=1, candidate_restores=1, trial_controls=p['length'], trial_physics=p['length']*50))
        self.trial_pending = None

    def dump(self, path, data):
        from .packet import dump, encode
        self.tick()
        _, arrays = encode(data)
        upper = sum(a.nbytes+8192 for a in arrays.values())+131072
        if self.packet_bytes+upper > 2*1024**3: raise Closed('UNIT_OUTPUT_CAP')
        result = dump(path, data)
        self.packet_bytes += sum(Path(path).with_suffix(s).stat().st_size for s in ('.json', '.npz'))
        return result

    def audit(self):
        if self.pending is not None or self.trial_pending is not None: raise ValueError('Unresolved native work')
        rows = [json.loads(line) for line in (self.run/'TRANSACTIONS.jsonl').read_text().splitlines()]
        totals = dict.fromkeys(TX_KEYS, 0)
        for index,row in enumerate(rows, 1):
            assert row['id'] == index and row['reserved'] == row['confirmed'] and row['status'] == 'COMPLETE_CONFIRMED'
            for key,count in row['reserved'].items(): totals[key] += count
        direct = dict.fromkeys(DIRECT_KEYS, 0)
        for line in (self.run/'DIRECT_CHARGES.jsonl').read_text().splitlines():
            row = json.loads(line); direct[row['key']] += row['count']
        assert all(self.used[k] == totals[k] == self.confirmed[k] for k in TX_KEYS)
        assert all(self.used[k] == direct[k] for k in DIRECT_KEYS)
        assert all(self.completed_physics[k] == self.confirmed[k+'_physics'] for k in ('live','trial','replay'))
        self.persist()
        return dict(status='PASS_ALL_22_NATIVE_FIELDS', fields=22, transactions=len(rows))
