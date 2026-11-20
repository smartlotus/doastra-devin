"""Reconcile the exact N26 interrupted budget without extending its cap."""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import hashlib
import json
from research.skill_recovery import common
from research.g2_diagnostic.control import dispatch_alive, launcher_alive
from research.banked_rotation import config
from research import lane_provenance

OUT = common.ROOT / 'reports/banked_rotation_20261012'
OBSERVED_DEAD = '2026-10-12T10:29:42.7608183+08:00'
EXPECTED_CONTRACT = 'e818178f8c438575456af457655e7ee1b1d957bda002e0ac5a7dc4bc1a99b890'


def inspect():
    cfg = config.load()
    config.validate(cfg)
    assert cfg['digest'] == EXPECTED_CONTRACT
    run = config.RUN
    state = common.read_json(run / 'PIPELINE_STATE.json')
    assert state['contract_digest'] == cfg['digest']
    if common.owner_alive(run) or common.owner_alive(run / 'evaluation') or dispatch_alive(run) or launcher_alive(state):
        raise ValueError('live owner, dispatcher or launcher; refusing reconciliation')
    for scope in (common.ROOT, run, run / 'bank', run / 'evaluation'):
        for name in ('STOP', 'PAUSE_REQUEST.json', 'BUDGET_EXHAUSTED.json'):
            if (scope / name).exists():
                raise ValueError('control signal retained: ' + str(scope / name))
    units = {}
    for stage in ('evaluation', 'teacher_queries'):
        count = 0
        for path in (run / 'evaluation' / 'units' / stage).glob('*.json'):
            receipt = common.read_json(path)
            row, arrays = common.episode_unit(run / 'evaluation', stage, receipt['key'])
            if stage == 'evaluation' and not lane_provenance.reconcile(arrays)['matches']:
                raise ValueError('committed action provenance mismatch')
            count += 1
        units[stage] = count
    if units != {'evaluation': 5, 'teacher_queries': 158}:
        raise ValueError('interrupted unit inventory changed')
    query_ledger = common.read_json(run / 'evaluation/teacher_query_ledger.json')
    if query_ledger != {'attempted_calls': 159, 'cap_calls': 288}:
        raise ValueError('attempted query budget drift')
    path = run / 'evaluation/budget_ledger.json'
    before = path.read_bytes()
    ledger = json.loads(before)
    if ledger['cap_seconds'] != 1200 or ledger['entries'] or abs(ledger['spent_seconds'] - 396.0620697) > 1e-8:
        raise ValueError('original time ledger drift')
    last_write = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
    observed = datetime.fromisoformat('2026-10-12T10:29:42.760818+08:00')
    # Charge the entire uncertain interval, including any idle portion. One
    # extra second covers filesystem-write timestamp precision. This is an
    # upper-bound debit, not a measurement of actual GPU activity or exit time.
    debit = (observed - last_write).total_seconds() + 1.0
    if debit < 0 or ledger['spent_seconds'] + debit >= ledger['cap_seconds']:
        raise ValueError('no positive remainder under conservative tail debit')
    return path, before, ledger, {
        'schema': 'n26-interrupted-tail-reconciliation-v1',
        'run': str(run), 'contract_digest': cfg['digest'],
        'old_worker': {'pid': 35868, 'created': 1791771008.574022},
        'old_ledger_sha256': hashlib.sha256(before).hexdigest(),
        'last_ledger_write_utc': last_write.isoformat(),
        'first_observed_dead': OBSERVED_DEAD,
        'observation_source': 'same-chat preceding agent tool observation, retained in handoff; current inspection reconfirms death',
        'exit_time_and_reason': 'unknown', 'tail_accounting': 'conservative upper bound, includes unknown idle time',
        'tail_debit_seconds': debit,
        'spent_before_seconds': ledger['spent_seconds'],
        'spent_after_seconds': ledger['spent_seconds'] + debit,
        'remaining_seconds': ledger['cap_seconds'] - ledger['spent_seconds'] - debit,
        'cap_seconds': ledger['cap_seconds'], 'units_verified': units,
        'teacher_query_ledger': query_ledger, 'uncommitted_attempt': 159,
        'budget_extended': False, 'scientific_inputs_changed': False,
        'recorded_utc': common.now_utc(),
    }


def main(apply=False):
    proof_path = OUT / 'INTERRUPTION_RECONCILIATION.json'
    if proof_path.exists():
        proof = common.read_json(proof_path)
        current = common.read_json(config.RUN / 'evaluation/budget_ledger.json')
        if not any(e.get('id') == 'n26-interruption-001' for e in current['entries']):
            raise ValueError('proof exists without ledger debit; inspect preserved transaction')
        print({'status': 'ALREADY_APPLIED', 'proof': str(proof_path)})
        return
    path, before, ledger, proof = inspect()
    if apply:
        with common.worker_session(config.RUN / 'control', stage='N26 exact interrupted-budget reconciliation'):
            path2, before2, ledger2, proof2 = inspect()
            if before2 != before:
                raise ValueError('ledger changed during reconciliation')
            OUT.mkdir(parents=True, exist_ok=True)
            archive = OUT / 'INTERRUPTED_BUDGET_ORIGINAL.json'
            if archive.exists() and archive.read_bytes() != before:
                raise ValueError('preserved original ledger differs')
            if not archive.exists():
                with archive.open('xb') as f:
                    f.write(before)
            proof['preserved_original'] = str(archive)
            common.write_json(proof_path, proof)
            ledger['spent_seconds'] = proof['spent_after_seconds']
            ledger['entries'].append({'id': 'n26-interruption-001',
                'seconds': proof['tail_debit_seconds'], 'kind': 'conservative_unmeasured_tail',
                'proof': str(proof_path), 'proof_sha256': common.sha256_file(proof_path)})
            common.write_json(path, ledger)
    print({'status': 'APPLIED' if apply else 'DRY_RUN', **proof})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--apply', action='store_true')
    main(parser.parse_args().apply)
