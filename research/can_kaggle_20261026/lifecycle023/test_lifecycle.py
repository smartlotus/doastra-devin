"""Real Linux processes, synthetic network only; no provider/credential access."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

from research.can_kaggle_20261026.lifecycle023 import lifecycle as m

ROOT = Path(__file__).resolve().parents[3]
REPORT = ROOT/'reports/can_kaggle_20261026/lifecycle023'


class FixtureAPI:
    def __init__(self, base, mode, contract):
        self.base, self.mode, self.contract = base, mode, contract
        self.calls = 0

    def request(self, *args, **kwargs):
        self.calls += 1
        rows = []
        if self.calls > 1 or self.mode == 'initial_error':
            if self.mode in ('error', 'initial_error'):
                raise ConnectionError('SYNTHETIC NETWORK FAILURE')
            if self.mode == 'hang':
                child = subprocess.Popen([sys.executable, '-B', '-c',
                    'import time;time.sleep(60)'], start_new_session=True)
                m.c.save(self.base/'NETWORK_DESCENDANT.json', m.c.proc(child.pid))
                time.sleep(60)
            if self.mode == 'stop':
                self.raw = json.dumps(dict(action='STOP', contract_sha256=self.contract)).encode()
                digest = hashlib.sha256(self.raw).hexdigest()
                rows = [dict(id='SYNTHETIC', name=m.t.generation(self.contract, 'stop')+'-'+digest,
                    size=len(self.raw), parents=['fixture_parent'],
                    appProperties=dict(sha256=digest, doastra_line='can'))]
        class Response:
            def json(self):
                return dict(files=rows)
            def close(self):
                pass
        return Response()

    def verify_bytes(self, identity, digest, size, target):
        target.write(self.raw)
        return len(self.raw)


class FixtureDrive:
    parent_id = 'fixture_parent'

    def __init__(self, base, mode):
        self.base, self.mode = base, mode

    def token_ready(self, deadline):
        # Test the ordering at the first instruction of existing finalize.
        barrier = json.loads((self.base/'lifecycle023/EXIT_BARRIER.json').read_text())
        assert barrier['poller_exit_confirmed'] and barrier['worker_exit_confirmed']
        for path in ('POLLER_IDENTITY.json', 'SUPERVISOR_IDENTITY.json'):
            identity = json.loads((self.base/'lifecycle023'/path).read_text())
            assert m.c.proc(identity['pid']) is None
        worker = json.loads((self.base/'owned_process021/WORKER_EXIT.json').read_text())
        for identity in worker['observed_processes']:
            assert m.c.proc(identity['pid']) is None
        m.c.save(self.base/'FINALIZE_STARTED.json', dict(epoch=time.time(), synthetic=True))
        if self.mode == 'finalize_error':
            raise ConnectionError('SYNTHETIC FINALIZE FAILURE')
        if self.mode == 'finalize_hang':
            time.sleep(60)

    def put(self, path, generation, deadline):
        if self.mode == 'finalize_orphan':
            child = subprocess.Popen([sys.executable, '-B', '-c',
                'import time;time.sleep(60)'], start_new_session=True)
            m.c.save(self.base/'FINALIZER_DESCENDANT.json', m.c.proc(child.pid))
        # Exercise existing archive/readback validation schema, never admission.
        return dict(tier=m.t.PROVIDER_TIER, provider_readback=True,
            sha256=m.t.sha(path), bytes=Path(path).stat().st_size,
            parent_id=self.parent_id, file_id='SYNTHETIC_ONLY')


def exercise(base, mode):
    base = Path(base)
    contract = m.t.sha(base/'NATIVE_CONTRACT.json')
    now = time.time()
    if mode == 'expired':
        deadline = now-1
    else:
        deadline = now+(.5 if mode == 'deadline' else 3)
    worker_code = (
        'import subprocess,sys,time\nfrom pathlib import Path\n'
        'p=Path.cwd()\n(p/"run").mkdir()\n(p/"run/raw.txt").write_text("fixture raw")\n'
        + ('time.sleep(.35)\n' if mode in ('normal','finalize_error','finalize_hang','finalize_orphan') else
           'child=subprocess.Popen([sys.executable,"-B","-c","import time;time.sleep(60)"],start_new_session=True)\n'
           '(p/"worker_descendant.pid").write_text(str(child.pid))\ntime.sleep(60)\n'))
    try:
        worker_argv = ([str(base/'missing_interpreter')] if mode == 'worker_error'
                       else [sys.executable, '-B', '-c', worker_code])
        result = m.run_lifecycle(argv=worker_argv,
            base=base, env=dict(os.environ), deadline_epoch=deadline,
            exit_deadline_epoch=now+5, finalize_deadline_epoch=now+6,
            api=FixtureAPI(base, mode, contract), drive=FixtureDrive(base, mode),
            parent_id='fixture_parent', contract_sha=contract, archive=base/'raw.tar',
            poll_seconds=.15, network_timeout_seconds=.25)
        outcome = dict(ok=True, result=result)
    except Exception as exc:
        outcome = dict(ok=False, error_type=type(exc).__name__, error=str(exc))
    outcome['children_remaining'] = m.c.descendants(os.getpid())
    outcome['elapsed_seconds'] = time.time()-now
    m.c.save(base/'TEST_OUTCOME.json', outcome)


@unittest.skipUnless(sys.platform == 'linux', 'Actual Linux required')
class Tests(unittest.TestCase):
    def case(self, mode):
        REPORT.mkdir(parents=True, exist_ok=True)
        base = Path(tempfile.mkdtemp(prefix=mode+'_', dir=REPORT))
        (base/'NATIVE_CONTRACT.json').write_text('{"synthetic_only":true}')
        unrelated = subprocess.Popen([sys.executable, '-B', '-c', 'import time;time.sleep(30)'])
        try:
            p = subprocess.run([sys.executable, '-B', '-m',
                'research.can_kaggle_20261026.lifecycle023.test_lifecycle', str(base), mode],
                cwd=ROOT, capture_output=True, text=True, timeout=15)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertIsNone(unrelated.poll())
            outcome = json.loads((base/'TEST_OUTCOME.json').read_text())
            self.assertEqual(outcome['children_remaining'], {})
            for name in ('NETWORK_DESCENDANT.json', 'FINALIZER_DESCENDANT.json'):
                if (base/name).exists():
                    self.assertIsNone(m.c.proc(json.loads((base/name).read_text())['pid']))
            if (base/'worker_descendant.pid').exists():
                self.assertIsNone(m.c.proc(int((base/'worker_descendant.pid').read_text())))
            return base, outcome
        finally:
            unrelated.terminate()
            unrelated.wait()

    def test_normal_exit_then_finalize(self):
        base, out = self.case('normal')
        self.assertTrue(out['ok'], out)
        self.assertFalse(out['result']['scientific_admission'])
        self.assertFalse(out['result']['resource_release_verified'])
        self.assertTrue((base/'FINAL_READBACK_022.json').exists())

    def test_remote_stop(self):
        base, out = self.case('stop')
        self.assertTrue(out['ok'], out)
        self.assertEqual(out['result']['reason'], 'REMOTE_STOP')
        self.assertTrue((base/'STOP').exists())

    def test_network_exception_stops_worker(self):
        base, out = self.case('error')
        self.assertTrue(out['ok'], out)
        self.assertEqual(out['result']['reason'], 'CONTROL_PROCESS_EXIT')
        self.assertTrue((base/'STOP').exists())

    def test_hanging_network_tree_stops_worker(self):
        base, out = self.case('hang')
        self.assertTrue(out['ok'], out)
        self.assertEqual(out['result']['reason'], 'CONTROL_NETWORK_TIMEOUT')
        self.assertLess(out['elapsed_seconds'], 3)

    def test_initial_control_failure_never_starts_worker(self):
        base, out = self.case('initial_error')
        self.assertFalse(out['ok'])
        self.assertFalse((base/'owned_process021').exists())
        self.assertFalse((base/'FINALIZE_STARTED.json').exists())

    def test_absolute_expired_deadline_never_starts(self):
        base, out = self.case('expired')
        self.assertFalse(out['ok'])
        self.assertEqual(out['error_type'], 'TimeoutError')
        self.assertFalse((base/'lifecycle023').exists())

    def test_original_deadline_not_reset(self):
        base, out = self.case('deadline')
        self.assertTrue(out['ok'], out)
        self.assertLess(out['elapsed_seconds'], 2)
        self.assertTrue((base/'STOP').exists())

    def test_finalize_failure_retains_raw(self):
        base, out = self.case('finalize_error')
        self.assertFalse(out['ok'])
        self.assertTrue((base/'run/raw.txt').exists())
        self.assertFalse((base/'FINAL_READBACK_022.json').exists())

    def test_unconfirmed_worker_exit_forbids_finalize(self):
        base, out = self.case('worker_error')
        self.assertFalse(out['ok'])
        self.assertIn('Worker exit not confirmed', out['error'])
        self.assertFalse((base/'FINALIZE_STARTED.json').exists())

    def test_finalize_hang_bounded_and_reaped(self):
        base, out = self.case('finalize_hang')
        self.assertFalse(out['ok'])
        self.assertEqual(out['error_type'], 'TimeoutError')
        self.assertLess(out['elapsed_seconds'], 6)
        self.assertFalse((base/'FINAL_READBACK_022.json').exists())

    def test_finalizer_descendant_prevents_completion(self):
        base, out = self.case('finalize_orphan')
        self.assertFalse(out['ok'])
        self.assertIn('Finalizer descendants remain', out['error'])
        self.assertFalse((base/'lifecycle023/RESULT.json').exists())


if __name__ == '__main__':
    if len(sys.argv) == 3:
        exercise(*sys.argv[1:])
    else:
        unittest.main(verbosity=2)
