"""Actual Linux CLI: exact supervised worker followed by bounded terminal archive."""
import argparse
from contextlib import contextmanager
import signal
import os
from pathlib import Path
import subprocess
import sys
import time
from research.pusht_formal_eval_20261024.ledger import read, file_sha, digest, durable_new
from ..evidence import require, checked



class SupervisorTermination(RuntimeError):
    """First external termination enters existing owned-child cleanup."""


@contextmanager
def termination_guard():
    """Handle one SIGTERM; further requests cannot interrupt finally/closeout.

    SIGKILL and machine loss remain uncatchable. The existing owned supervisor
    still supplies finite child deadlines and exact descendant closure.
    """
    previous = signal.getsignal(signal.SIGTERM)
    state = dict(requested=False, phase='idle')
    def terminate(signum, frame):
        if state['requested']:
            return
        state['requested'] = True
        if state['phase'] in ('work', 'closeout'):
            raise SupervisorTermination('SIGTERM_REQUESTED_BOUNDED_CLOSEOUT')
    signal.signal(signal.SIGTERM, terminate)
    try:
        yield state
    finally:
        signal.signal(signal.SIGTERM, previous)


def terminal_view(root, scope, output):
    """Read closed-worker local evidence even when it could not write a final JSON."""
    from ..evidence import Evidence, UNKNOWN
    from ..adapter import validate_scope
    from research.pusht_formal_eval_20261024.ledger import Ledger
    from research.pusht_formal_eval_20261024.design import matrix
    evidence = Evidence(root, scope['inheritance'])
    validate_scope(scope, evidence)
    # The original read-only state method needs these fields, not its file-writing
    # constructor. No old or new COMMIT is manufactured during terminal recovery.
    reader = object.__new__(Ledger)
    reader.folder = Path(output) / 'evaluation'
    reader.contract = evidence.value['contract']
    reader.identity = digest(reader.contract)
    reader.units = {u['id']:u for u in matrix()}
    if (reader.folder/'CONTRACT.json').exists():
        require(read(reader.folder/'CONTRACT.json') == reader.contract, 'Terminal original contract')
    if (reader.folder/'RECOVERY351.json').exists():
        require(read(reader.folder/'RECOVERY351.json') == dict(scope_sha256=digest(scope),
                inheritance_sha256=scope['inheritance']['sha256']), 'Terminal scope identity')
    inherited = {r['unit']:r for r in evidence.value['inherited']}
    rows, commits = [], []
    for unit in matrix():
        key = unit['id']
        if key in inherited or key in UNKNOWN:
            require(not reader.directory(key).exists(), 'No invented inherited terminal journal')
            status = inherited[key]['outcome'] if key in inherited else 'UNKNOWN_OPEN_NO_REPLAY'
        else:
            status = reader.state(key)
            if status in ('SUCCESS','FAILURE','INVALID_INITIAL'):
                commits.append(read(reader.directory(key)/'COMMIT.json'))
        rows.append(dict(unit, status=status))
    return dict(denominator=384, rows=rows,
        counts={s:sum(r['status']==s for r in rows) for s in
                ('SUCCESS','FAILURE','INVALID_INITIAL','UNKNOWN_OPEN_NO_REPLAY','NOT_RUN')},
        inherited_measured=evidence.value['inherited'], new_original_commits=commits,
        historical_costs=scope['historical_costs'], confirmatory_statistics_allowed=False,
        provider_release_confirmed=False)


def archive_terminal(root, config, scope, publisher=None):
    """All local scientific worker bytes, including partial cases, no execution."""
    from research.pusht_formal_act_20261024.portable_unit.provider_persistence import archive_files, TIER
    root = Path(root).resolve()
    output = (root / config['output']).resolve()
    terminal = (root / config['terminal_output']).resolve()
    output.relative_to(root); terminal.relative_to(root)
    require(output != terminal and not terminal.is_relative_to(output), 'Terminal must be outside worker tree')
    terminal.mkdir(parents=True, exist_ok=True)
    view = terminal / 'TERMINAL_VIEW.json'
    try:
        durable_new(view, terminal_view(root, scope, output))
    except Exception as error:
        # Still retain all raw files if corruption prevents a trustworthy summary.
        durable_new(terminal/'VIEW_ERROR.json', dict(error_type=type(error).__name__))
    files = {}
    for path in output.rglob('*'):
        require(not path.is_symlink(), 'No indirect paths in scientific archive')
        if path.is_file():
            files['worker/' + path.relative_to(output).as_posix()] = path
    files['SCOPE.json'] = checked(root, config['scope'])
    files['INHERITANCE.json'] = checked(root, scope['inheritance'])
    for name in ('TERMINAL_VIEW.json','VIEW_ERROR.json'):
        if (terminal/name).exists(): files[name] = terminal/name
    inventory = {name:dict(bytes=p.stat().st_size, sha256=file_sha(p)) for name,p in files.items()}
    manifest = terminal / 'INVENTORY.json'
    durable_new(manifest, dict(scope_sha256=digest(scope), files=inventory,
                original_denominator=384, inherited_unknowns=scope['unknown'],
                provider_release_confirmed=False))
    files['INVENTORY.json'] = manifest
    archive = archive_files(terminal / 'TERMINAL.tar', files)
    expected = dict(sha256=file_sha(archive), bytes=archive.stat().st_size,
                    generation='act-recovery351-terminal-' + digest([scope, inventory]))
    durable_new(terminal / 'LOCAL_ARCHIVE.json', expected)
    if publisher is None:
        return expected  # Offline CPU verification only; never labeled provider durable.
    durable_new(terminal / 'UPLOAD_INTENT.json', expected)
    result = publisher.publish(archive, expected['generation'])
    require(result.get('tier') == TIER and bool(result.get('file_id')) and
            all(result.get(k) == v for k,v in expected.items()), 'Exact terminal full-byte provider readback')
    durable_new(terminal / 'PROVIDER.json', result)
    return result


def child(root, config, config_path, mode):
    from research.act_time_mix_20261021.formal_v1.cloud_entry import linux_identity
    claim = read(root / config['terminal_output'] / 'SUPERVISOR.json')
    require(claim['config_sha256'] == file_sha(config_path) and
            claim['identity'] == linux_identity(os.getppid()), 'Exact live supervisor/config required')
    if mode == 'work':
        from .production import validate, Hooks
        from .core import execute
        scope, runtime, paths = validate(root, config)
        return execute(root, scope, root / config['output'], Hooks(root,config,scope,paths), runtime=runtime)
    scope = read(checked(root, config['scope']))
    require(read(root/config['output']/'SUPERVISOR_WORK_EXIT.json').get('writer_closure_confirmed') is True,
            'Closed original supervised writer required before terminal read')
    # The supervising parent has already checked deployment/source/model bindings.
    # Do not require an unexpired compute admission merely to preserve partials.
    from research.pusht_formal_act_20261024.portable_unit.access_boundary import from_manifest
    from research.pusht_formal_act_20261024.portable_unit.provider_persistence import Publisher
    runtime_manifest = read(checked(root, config['runtime_manifest']))
    # Make the local complete archive first, even when credential setup fails.
    archive_terminal(root, config, scope)
    boundary = from_manifest(root, runtime_manifest)
    publisher = Publisher.from_manifest(root, runtime_manifest, boundary)
    terminal = root / config['terminal_output']
    expected = read(terminal / 'LOCAL_ARCHIVE.json')
    durable_new(terminal / 'UPLOAD_INTENT.json', expected)
    receipt = publisher.publish(terminal / 'TERMINAL.tar', expected['generation'])
    require(receipt.get('tier') == 'PROVIDER_API_FULL_BYTE_SHA256_READBACK' and
            receipt.get('file_id') and all(receipt.get(k) == v for k,v in expected.items()),
            'Original terminal full readback required')
    durable_new(terminal / 'PROVIDER.json', receipt)
    return receipt


def supervise(root, config_path, *, termination=None):
    if termination is None:
        with termination_guard() as guarded:
            return supervise(root, config_path, termination=guarded)
    from .production import validate
    from research.act_eval_suffix_kaggle_20261026.prospective_mainline001.owned import supervise as owned, descendants
    from research.act_time_mix_20261021.formal_v1.cloud_entry import linux_identity
    root = Path(root).resolve(); config_path = Path(config_path).resolve()
    config_path.relative_to(root)
    config = read(config_path)
    scope, _, _ = validate(root, config)
    output, terminal = root / config['output'], root / config['terminal_output']
    require(not terminal.exists(), 'Fresh supervisor output required; no retries of old publication')
    require(not output.exists(), 'Fresh independent worker output required; never overlay old run')
    terminal.mkdir(parents=True)
    output.mkdir(parents=True, exist_ok=True)
    durable_new(terminal / 'SUPERVISOR.json', dict(identity=linux_identity(os.getpid()),
        config_sha256=file_sha(config_path), scope_sha256=digest(scope)))
    deadline = scope['started_wall'] + scope['budget']['wall_seconds']
    command = [sys.executable, '-B', '-m', __package__ + '.supervisor',
               '--root', str(root), '--config', str(config_path)]
    work_error = close_error = None
    try:
        remaining = deadline - time.time() - config['closeout_reserve_seconds']
        require(remaining > 0, 'No new compute after reserved closeout boundary')
        if termination is not None and termination['requested']:
            raise SupervisorTermination('SIGTERM_BEFORE_WORK')
        with (output / 'PROCESS.log').open('xb') as stream:
            if termination is not None: termination['phase'] = 'work'
            owned(command + ['--mode','work'], output / 'STOP', remaining,
                  grace=min(config['stop_grace_seconds'], remaining), cwd=root,
                  stdout=stream, stderr=subprocess.STDOUT)
    except BaseException as error:
        work_error = dict(type=type(error).__name__, message=str(error))
    finally:
        if termination is not None: termination['phase'] = 'cleanup'
        closed = not descendants()
        durable_new(output / 'SUPERVISOR_WORK_EXIT.json', dict(error=work_error,
                    observed_wall=time.time(), writer_closure_confirmed=closed, provider_release_confirmed=False))
        try:
            require(closed, 'Owned writer closure unresolved; do not archive changing files')
            remaining = deadline - time.time()
            require(remaining > 0, 'Total wall exhausted; local worker evidence retained')
            with (terminal / 'CLOSEOUT.log').open('xb') as stream:
                if termination is not None: termination['phase'] = 'closeout'
                owned(command + ['--mode','closeout'], terminal / 'CLOSEOUT_STOP', remaining,
                      grace=min(config['stop_grace_seconds'], remaining), cwd=root,
                      stdout=stream, stderr=subprocess.STDOUT)
        except BaseException as error:
            close_error = dict(type=type(error).__name__, message=str(error))
        if termination is not None: termination['phase'] = 'cleanup'
        durable_new(terminal / 'SUPERVISOR_TERMINAL.json', dict(work_error=work_error,
                    closeout_error=close_error, provider_receipt_present=(terminal/'PROVIDER.json').exists(),
                    provider_release_confirmed=False, observed_wall=time.time()))
    if work_error or close_error:
        raise RuntimeError('Bounded recovery worker/closeout did not fully succeed; inspect preserved terminal records')
    return read(terminal / 'SUPERVISOR_TERMINAL.json')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--mode', choices=('supervise','work','closeout'), default='supervise')
    a = p.parse_args()
    if a.mode == 'supervise':
        return supervise(a.root, a.config)
    return child(a.root.resolve(), read(a.config), a.config, a.mode)


if __name__ == '__main__':
    main()
