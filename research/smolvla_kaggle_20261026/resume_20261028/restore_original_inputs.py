"""Source-only continuation adapter. Run on Root's admitted Linux VM, not deploy()."""
import argparse
import importlib.util
import json
from pathlib import Path
import signal
import sys

SOURCE = dict(file_id='1BShcDp0qSVMyCcPHWPGTdxIosiM1lqGA', bytes=1019484160,
              sha256='b7dc1409faec8592abfa3791edb389d4e47aaeb4e1c9640c45872c7ead0da457')


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def restore(root, packet, entry, storage_factory):
    """No worker, qualification, budget update or old archive state extraction."""
    root = Path(root).resolve()
    before = entry.preflight(root, runtime=False)
    if not before['pass']:
        raise ValueError('Continuation integrity/owner check failed: ' + repr(before['errors']))
    binding = packet.read(root / 'INPUT_BINDINGS.json')['source']
    if any(binding.get(k) != v for k, v in SOURCE.items()):
        raise ValueError('Wrong original source binding')
    required = packet.read(root / 'INPUT_MANIFEST.json')
    if len(required) != 79 or len({r['path'] for r in required}) != 79:
        raise ValueError('Expected exactly 79 original inputs')
    if any(not r['path'].startswith('inputs/source/') for r in required):
        raise ValueError('Input must be below inputs/source')
    if before['missing_input_count'] != 79:
        raise ValueError('Expected unhydrated continuation; reconcile partial/existing inputs first')
    budget = (root / 'runs/cloud/BUDGET.json').read_bytes()
    archive = root / 'source_inputs.tar'
    receipt = None
    if not archive.exists():
        receipt = storage_factory(root).fetch(binding, archive)
    # hydrate_inputs checks the entire archive identity before extracting only inputs.
    result = packet.hydrate_inputs(archive, root)
    after = entry.preflight(root, runtime=False)
    if not after['pass'] or after['missing_input_count'] or budget != (root / 'runs/cloud/BUDGET.json').read_bytes():
        raise ValueError('Post-hydration continuation changed; retain destination, do not execute')
    return dict(result, source=SOURCE, download_receipt=receipt,
                continuation_members_unchanged=True, budget_unchanged=True,
                accepted_base_episodes=7, worker_started=False, runtime_admitted=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--packet-code', required=True, type=Path)
    args = parser.parse_args()
    if sys.platform != 'linux':
        raise RuntimeError('Remote Linux only: do not stage the archive on the local Windows disk')
    root = args.root.resolve()
    sys.path.insert(0, str(root))
    packet = load('smol_packet_receiver', args.packet_code)
    entry = load('smol_continuation_entry', root / 'resume_entry.py')
    # Verify the saved closure before importing its actual transport/controller code.
    preflight = entry.preflight(root, runtime=False)
    if not preflight['pass']:
        raise ValueError('Continuation integrity/owner check failed')
    storage = load('smol_input_storage', root / 'api_storage.py')
    remote = load('smol_original_io_guard', root / 'remote.py')
    # Original guard requires current lease, cost admission, short credential and STOP.
    # 300 seconds is the existing source-fetch allowance; reserve180 for closeout.
    remote.check(480)
    lease = packet.read(root / 'LEASE.json')
    import time
    if time.time() + 480 >= lease['hard_deadline']:
        raise TimeoutError('Source restoration plus persistence reserve unavailable')
    def expired(*unused):
        raise TimeoutError('Source-only restoration 300s limit; retain partial state for reconciliation')
    prior = signal.signal(signal.SIGALRM, expired)
    signal.alarm(300)
    try:
        result = restore(root, packet, entry, storage.Storage)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, prior)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
