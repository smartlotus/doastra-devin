import importlib.util
import sys
import tempfile
import threading
import time
import unittest
import uuid
from pathlib import Path

from .contents import Contents, digest
from .relay import host_exchange, worker_exchange

ROOT = Path(__file__).resolve().parents[4]
PROTOCOL_DIR = ROOT / 'reports/branch1_t1_confirm_r2_qual_20261021'


class Memory:
    def __init__(self):
        self.rows = {}

    def put(self, key, raw):
        if key in self.rows:
            raise ValueError('duplicate provider write')
        self.rows[key] = bytes(raw)
        return {'sha256': digest(raw), 'bytes': len(raw)}

    def get(self, key):
        if key not in self.rows:
            raise FileNotFoundError(key)
        return self.rows[key]


def load_protocol():
    old = {n: sys.modules.get(n) for n in ('protocol', 'boundary', 'controller_offer')}
    loaded = {}
    for name in old:
        spec = importlib.util.spec_from_file_location(name, PROTOCOL_DIR / (name + '.py'))
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        loaded[name] = module
    return loaded, old


class Objects:
    pending = False

    def put(self, path, generation, cap):
        p = Path(path)
        return {'tier': 'LOCAL_FIXTURE_FULL_BYTE_READBACK',
                'sha256': digest(p.read_bytes()), 'bytes': p.stat().st_size}


class Auth:
    def __init__(self, protocol):
        self.protocol = protocol

    def bearer(self, force=True):
        return 'FIXTURE_NEW', self._expiry()

    def _expiry(self):
        from datetime import datetime, timezone, timedelta
        return datetime.now(timezone.utc) + timedelta(seconds=3600)


class RelayTests(unittest.TestCase):
    def test_original_handshake_over_event_mirror(self):
        modules, old = load_protocol()
        protocol, boundary = modules['protocol'], modules['boundary']
        try:
            with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
                root = Path(tmp)
                worker, host = root / 'worker', root / 'host'
                (worker / 'private').mkdir(parents=True)
                host.mkdir()
                slot = worker / 'private/access.json'
                protocol.immutable(slot, dict(access_token='FIXTURE_OLD',
                    expires_at_epoch=time.time() + 1,
                    scopes=sorted(protocol.SCOPES)))
                context = dict(task_id='B1-PAIRED-EVAL-20261027',
                    endpoint='LOCAL_PROTOCOL_FIXTURE', notebook_uuid=str(uuid.uuid4()),
                    source_packet_sha256='a' * 64)
                rid = 'data_renew_001'
                worker_contents = Contents(Memory(), root / 'worker-journal', '/b1', context, rid)
                # Both Contents objects must share the same provider store.
                backend = Memory()
                worker_contents = Contents(backend, root / 'worker-journal', '/b1', context, rid)
                host_contents = Contents(backend, root / 'host-journal', '/b1', context, rid)
                binding = dict(boundary_protocol=protocol.PROTOCOL,
                    endpoint=context['endpoint'], hard_deadline_epoch=time.time() + 400,
                    execution_mode='LOCAL_PROTOCOL_FIXTURE')
                state = dict(opened_root=None, scientific_write_inflight=False,
                             credential_renewals=0)
                campaign = dict(credential_required_validity_seconds=1290,
                                credential_wait_seconds=10)
                result = {}
                def worker_run():
                    try:
                        result['value'] = worker_exchange(
                            worker, state, Objects(), binding, campaign,
                            worker_contents, PROTOCOL_DIR, rid, time.time() + 25,
                            modules=modules)
                    except BaseException as exc:
                        result['error'] = exc
                wt = threading.Thread(target=worker_run)
                ht = threading.Thread(target=lambda: result.update(host=host_exchange(
                    host_contents, host, binding, Auth(protocol), PROTOCOL_DIR,
                    host / 'private', rid, time.time() + 25, modules=modules)))
                wt.start(); ht.start(); wt.join(27); ht.join(27)
                self.assertFalse(wt.is_alive()); self.assertFalse(ht.is_alive())
                self.assertNotIn('error', result, repr(result.get('error')))
                self.assertEqual(result['value']['status'], 'ACTIVE_CONFIRMED')
                self.assertEqual(state['credential_renewals'], 1)
        finally:
            for name, value in old.items():
                if value is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = value


if __name__ == '__main__':
    unittest.main()
