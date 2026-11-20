"""Bind successor dispatch to the verified lifecycle; admission stays separate."""
import hashlib
import json
import math
from pathlib import Path


def bind(*, base, api, drive, exit_deadline_epoch, archive):
    """Return successor.dispatch's run_owned callback, with no provider I/O.

    Root supplies an actual admitted contract and an exit boundary within its
    existing sync window. This binding never asserts admission or release.
    """
    from research.can_kaggle_20261026.lifecycle023.lifecycle import run_lifecycle
    base = Path(base).resolve(strict=True)
    contract_path = base / 'NATIVE_CONTRACT.json'
    raw = contract_path.read_bytes()
    pinned = hashlib.sha256(raw).hexdigest()
    contract = json.loads(raw)
    sync = contract['sync_deadline_epoch']
    stop = contract['stop_new_native_epoch']
    if any(type(v) not in (int, float) or not math.isfinite(v)
           for v in (sync, stop, exit_deadline_epoch)):
        raise ValueError('Actual finite contract boundaries required')
    if not stop < exit_deadline_epoch < sync:
        raise ValueError('Exit window must fit inside original sync budget')
    archive = Path(archive).resolve()
    archive.relative_to(base)
    if archive.exists():
        raise FileExistsError('Existing closeout archive retained')

    def run_owned(*, argv, base: Path, env, deadline_epoch,
                  no_progress_seconds, collect_and_finalize):
        actual = Path(base).resolve(strict=True)
        if actual != contract_path.parent or collect_and_finalize is not True:
            raise ValueError('Exact owner and mandatory collection required')
        if hashlib.sha256(contract_path.read_bytes()).hexdigest() != pinned:
            raise ValueError('Contract changed after transport binding')
        if not deadline_epoch <= stop or not deadline_epoch < exit_deadline_epoch:
            raise ValueError('Dispatch deadline exceeds frozen window')
        reservation = json.loads((actual / 'DISPATCH_RESERVED.json').read_bytes())
        if (reservation.get('contract_sha256') != pinned
                or reservation.get('deadline_epoch') != deadline_epoch
                or reservation.get('replay') is not False):
            raise ValueError('Actual dispatch reservation required')
        return run_lifecycle(argv=argv, base=actual, env=env,
            deadline_epoch=deadline_epoch, exit_deadline_epoch=exit_deadline_epoch,
            finalize_deadline_epoch=sync, api=api, drive=drive,
            parent_id=drive.parent_id, contract_sha=pinned, archive=archive,
            no_progress_seconds=no_progress_seconds)
    return run_owned
