"""Immutable episode receipts. An OPEN without COMMIT is never executed again."""
import json
import os
from pathlib import Path
from .formal_contract import digest, file_sha, read, units


def durable_new(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf8') as f:
        json.dump(value, f, sort_keys=True, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())


class Ledger:
    def __init__(self, folder, contract):
        self.folder = Path(folder); self.contract = contract
        self.identity = digest(contract); self.units = {u['id']: u for u in units(contract)}
        self.folder.mkdir(parents=True, exist_ok=True)
        binding = self.folder / 'CONTRACT.json'
        if binding.exists():
            if read(binding) != contract: raise ValueError('Resume contract differs')
        else: durable_new(binding, contract)

    def directory(self, unit):
        if unit not in self.units: raise ValueError('Unregistered episode')
        return self.folder / 'episodes' / digest(unit)

    def state(self, unit):
        d = self.directory(unit)
        if (d / 'COMMIT.json').exists():
            receipt = read(d / 'COMMIT.json')
            if receipt['contract_sha256'] != self.identity or receipt['unit'] != unit:
                raise ValueError('Committed identity differs')
            if not (d / 'OPEN.json').exists(): raise ValueError('Commit without OPEN')
            for name, sha in receipt['files'].items():
                if Path(name).name != name or file_sha(d / name) != sha:
                    raise ValueError('Committed evidence differs')
            return receipt['outcome']
        return 'UNKNOWN_OPEN_NO_REPLAY' if (d / 'OPEN.json').exists() else 'NOT_RUN'

    def open(self, unit):
        if self.state(unit) != 'NOT_RUN': raise ValueError('Already opened; no replay')
        durable_new(self.directory(unit) / 'OPEN.json',
                    dict(unit=unit, contract_sha256=self.identity, status='OPEN'))

    def commit(self, unit, outcome, row, files):
        if outcome not in ('SUCCESS', 'FAILURE', 'INVALID_INITIAL'):
            raise ValueError('Unknown outcome cannot be committed as a scientific result')
        if self.state(unit) != 'UNKNOWN_OPEN_NO_REPLAY': raise ValueError('Not an open episode')
        d = self.directory(unit)
        for name in files:
            if Path(name).name != name: raise ValueError('Evidence must be within episode')
        durable_new(d / 'COMMIT.json', dict(unit=unit, contract_sha256=self.identity,
                    outcome=outcome, row=row, files={name: file_sha(d / name) for name in files}))

    def summary(self):
        rows = [dict(self.units[key], status=self.state(key)) for key in self.units]
        return dict(contract_sha256=self.identity, denominator=36, independent_roots=6,
                    rows=rows, counts={s: sum(r['status'] == s for r in rows)
                    for s in ('SUCCESS', 'FAILURE', 'INVALID_INITIAL', 'UNKNOWN_OPEN_NO_REPLAY', 'NOT_RUN')})

    def next_unit(self):
        rows = self.summary()['rows']
        if any(r['status'] == 'UNKNOWN_OPEN_NO_REPLAY' for r in rows):
            raise ValueError('Unresolved OPEN: stop and preserve; do not replay or silently skip')
        return next((self.units[r['id']] for r in rows if r['status'] == 'NOT_RUN'), None)
