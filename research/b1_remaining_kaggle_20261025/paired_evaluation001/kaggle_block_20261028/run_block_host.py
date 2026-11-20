"""Serve the B1 block's data_renew_NNN T1 events from the existing owner.

Waits for each renewal request through the event store and completes the
original offer/confirm handshake with the local credential owner.  It creates
no credential and never retries an uncertain event.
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
    parser.add_argument('--deadline-seconds', type=int, default=14400)
    parser.add_argument('--max-rids', type=int, default=40)
    parser.add_argument('--remote', default='/b1-t1/block-20261028-001')
    args = parser.parse_args()
    prepared = json.loads(Path(args.prepared).read_bytes())
    root = Path(args.private_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + args.deadline_seconds
    endpoint = prepared['endpoint']
    context = {'task_id': 'B1-PAIRED-EVAL-20261027', 'endpoint': endpoint,
               'notebook_uuid': prepared['notebook_uuid'],
               'source_packet_sha256': 'ff1d2f534e0225ee6fb3b05fc1db13ea816b1d7bb028e435f2b0a8ef29b4fc40'}
    auth = LocalAuth(private=DRIVE_PRIVATE)
    api = DriveAPI(auth)
    store_private = root / 'store'
    store_private.mkdir(parents=True, exist_ok=True)
    namespaces = store_private / 'namespaces.json'
    if not namespaces.exists():
        namespaces.write_text(json.dumps(
            {'b1': {'id': '1CnEC9iU0jTBs3N4kvNfa7PUC-SujCSTh', 'status': 'READY'}},
            sort_keys=True) + '\n', encoding='utf-8')
    backend = store_backend.Backend(Store(api, private=store_private))
    binding = {'boundary_protocol': 'doastra.b1.T1.kernel_free.v1', 'endpoint': endpoint,
               'hard_deadline_epoch': deadline, 'execution_mode': 'KAGGLE_KERNEL_T1'}
    results = []
    for n in range(1, args.max_rids + 1):
        rid = 'data_renew_' + str(n).zfill(3)
        probe_private = root / ('probe_' + rid)
        probe_private.mkdir(parents=True, exist_ok=True)
        event = contents_module.Contents(backend, probe_private, args.remote, context, rid)
        request_name = 'T1_REQUEST_' + rid + '.json'
        found = False
        attempt = 0
        transient = 0
        while time.time() < deadline:
            attempt += 1
            probe = probe_private / ('probe-%d.json' % attempt)
            try:
                event.download(args.remote + '/' + request_name, probe)
                found = True
                break
            except FileNotFoundError:
                transient = 0
                time.sleep(1.0)
            except BaseException as error:
                transient += 1
                results.append(dict(rid=rid, status='PROBE_TRANSIENT',
                                    attempt=attempt, transient=transient,
                                    error=type(error).__name__ + ': ' + str(error)[:150]))
                if transient >= 10:
                    results.append(dict(rid=rid, status='PROBE_ERROR_TERMINAL'))
                    break
                time.sleep(min(30.0, 2.0 * transient))
        if not found:
            break
        host_root = root / rid / 'host'
        controller = root / rid / 'controller'
        host_event = contents_module.Contents(backend, root / rid / 'events', args.remote,
                                              context, rid)
        rid_deadline = min(deadline, time.time() + 900)
        try:
            value = kaggle_runtime.host_main(host_event, host_root, binding, auth, PROTOCOL,
                                             controller, rid, rid_deadline)
            results.append(dict(rid=rid, status='CONFIRMED',
                                result={k: value.get(k) for k in
                                        ('candidate_sha256', 'expires_at_epoch', 'status')}))
        except BaseException as error:
            results.append(dict(rid=rid, status='TERMINAL_FAILURE',
                                error=type(error).__name__ + ': ' + str(error)[:300]))
            break
    summary = dict(status='BLOCK_HOST_DONE', endpoint=endpoint, events=results,
                   deadline_epoch=deadline, finished_epoch=time.time())
    (root / 'HOST_RESULT.json').write_text(json.dumps(summary, indent=1, sort_keys=True) + '\n',
                                           encoding='utf-8')
    print(json.dumps(summary, indent=1, sort_keys=True))


if __name__ == '__main__':
    main()
