"""Run the bounded B1 T1 host handshake for one prepared qualification.

The host is the only credential owner: it refreshes the existing OAuth token,
publishes one candidate OFFER through the event-scoped Contents store and
confirms the worker's probe.  It never creates a VM or a scientific result.
"""
import argparse
import json
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
ADAPTER = ROOT / 'research/b1_remaining_kaggle_20261025/paired_evaluation001/kaggle_t1_transport001'
PROTOCOL = ROOT / 'reports/branch1_t1_confirm_r2_qual_20261021'
TRANSPORT = ROOT / 'webhelp/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/drive_transport_20261021'
DRIVE_PRIVATE = ROOT / '.runtime/drive_transport_20261021/private'

if sys.platform == 'win32':
    # Single-writer host for one event; the pinned transport's fcntl advisory
    # lock is replaced by a no-op on Windows (the worker is a separate VM).
    _fcntl = types.ModuleType('fcntl')
    _fcntl.LOCK_EX = _fcntl.LOCK_NB = _fcntl.LOCK_UN = 0
    _fcntl.flock = lambda *a, **k: None
    sys.modules['fcntl'] = _fcntl

sys.path.insert(0, str(TRANSPORT))
PACKAGE = types.ModuleType('b1_kaggle_adapters')
PACKAGE.__path__ = [str(ADAPTER)]
sys.modules['b1_kaggle_adapters'] = PACKAGE
from b1_kaggle_adapters import contents as contents_module  # noqa: E402
from b1_kaggle_adapters import kaggle_runtime, store_backend  # noqa: E402
from drive_transport_models_v2 import DriveAPI, LocalAuth, Store  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepared', required=True)
    parser.add_argument('--private-root', required=True)
    parser.add_argument('--store-private', default=None)
    parser.add_argument('--hard-seconds', type=int, default=1800)
    args = parser.parse_args()
    prepared = json.loads(Path(args.prepared).read_bytes())
    root = Path(args.private_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    endpoint = prepared['endpoint']
    request_id = 'qualification_renewal'
    remote = '/b1-t1/qualification-20261028-001'
    notebook_uuid = prepared['notebook_uuid']
    task_context = {'task_id': 'B1-PAIRED-EVAL-20261027', 'endpoint': endpoint,
                    'notebook_uuid': notebook_uuid,
                    'source_packet_sha256': 'ff1d2f534e0225ee6fb3b05fc1db13ea816b1d7bb028e435f2b0a8ef29b4fc40'}
    auth = LocalAuth(private=DRIVE_PRIVATE)
    api = DriveAPI(auth)
    store_private = Path(args.store_private) if args.store_private else (DRIVE_PRIVATE)
    store_private.mkdir(parents=True, exist_ok=True)
    namespaces = store_private / 'namespaces.json'
    if not namespaces.exists():
        namespaces.write_text(json.dumps(
            {'b1': {'id': '1CnEC9iU0jTBs3N4kvNfa7PUC-SujCSTh', 'status': 'READY'}},
            sort_keys=True) + '\n', encoding='utf-8')
    store = Store(api, private=store_private)
    backend = store_backend.Backend(store)
    event_private = root / 'events'
    contents = contents_module.Contents(backend, event_private, remote, task_context, request_id)
    now = time.time()
    binding = {'boundary_protocol': 'doastra.b1.T1.kernel_free.v1', 'endpoint': endpoint,
               'hard_deadline_epoch': now + args.hard_seconds,
               'execution_mode': 'KAGGLE_KERNEL_T1'}
    deadline = now + args.hard_seconds - 310
    record = dict(status='HOST_STARTED', started_epoch=now, endpoint=endpoint,
                  notebook_uuid=notebook_uuid, deadline_epoch=deadline,
                  hard_deadline_epoch=binding['hard_deadline_epoch'], request_id=request_id)
    (root / 'HOST_STARTED.json').write_text(json.dumps(record, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(record, indent=1), flush=True)
    try:
        result = kaggle_runtime.host_main(contents, root / 'host', binding, auth, PROTOCOL,
                                          root / 'controller', request_id, deadline)
        status = 'HOST_CONFIRMED'
    except BaseException as error:
        result = {'error_type': type(error).__name__, 'error': str(error)[:300]}
        status = 'HOST_TERMINAL_FAILURE'
    final = dict(record, status=status, finished_epoch=time.time(), result=result)
    (root / 'HOST_RESULT.json').write_text(json.dumps(final, indent=1, sort_keys=True) + '\n',
                                           encoding='utf-8')
    print(json.dumps(final, indent=1, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
