"""Archived source identity and zero-work claims survive both auxiliary profiles."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest

TASK = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TASK / 'research/ab_a_next'))
import auxiliary_cpu_ci_transfer as worker


class AuxiliaryTransferTests(unittest.TestCase):
    def test_both_profiles_bind_parser_bytes_and_reject_nonzero_work(self):
        base = worker.load_base(TASK.parent / 'ab_a_native_env/research/ab_a/a02_ci_transfer.py')
        for run_id, settings in worker.RUNS.items():
            for queries in (0, 1):
                with self.subTest(run_id=run_id, queries=queries), tempfile.TemporaryDirectory(dir=TASK / '.ops/local') as tmp:
                    encode = lambda value: json.dumps(value, separators=(',', ':')).encode()
                    inputs = encode(dict(run_id=run_id))
                    parser = b'# synthetic source\n'
                    compute = encode(dict(run_id=run_id, pins_sha256=hashlib.sha256(inputs).hexdigest(),
                        source_sha256=hashlib.sha256(parser).hexdigest(), automatic_replay=False,
                        status='CPU_COMPUTED_DURABLE_UPLOAD_PENDING', native_calls=0, policy_queries=queries,
                        optimizer_updates=0, model_loads=0, new_Y_labels=0))
                    bodies = {'INPUTS.json': inputs, 'COMPUTE.json': compute, settings['parser']: parser}
                    pin = lambda name, body: dict(name=name, bytes=len(body), sha256=hashlib.sha256(body).hexdigest())
                    members = [pin(name, body) for name, body in bodies.items()]
                    bodies['MANIFEST.json'] = encode(dict(files=members))
                    members.append(pin('MANIFEST.json', bodies['MANIFEST.json']))
                    path = Path(tmp) / 'synthetic.tar.gz'
                    with tarfile.open(path, 'w:gz') as archive:
                        for name, body in bodies.items():
                            info = tarfile.TarInfo(name)
                            info.size = len(body)
                            archive.addfile(info, io.BytesIO(body))
                    spec = dict(run_id=run_id, archive=dict(files=members))
                    if queries:
                        with self.assertRaises(Exception):
                            worker.verify_payload(path, spec, base, settings['parser'])
                    else:
                        worker.verify_payload(path, spec, base, settings['parser'])


if __name__ == '__main__':
    unittest.main()
