"""Read the existing private archive into bounded RAM and run one frozen audit."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

HERE = Path(__file__).resolve().parent


def proof(raw):
    return dict(bytes=len(raw), sha256=sha256(raw).hexdigest())


def execute(project_root, output, proxy):
    if output.exists():
        raise FileExistsError(output)
    freeze = json.loads((HERE / 'FROZEN_001.json').read_bytes())
    for name, pin in freeze['stage_files'].items():
        if proof((HERE / name).read_bytes()) != pin:
            raise ValueError('Frozen stage source differs: ' + name)
    spec = importlib.util.spec_from_file_location('frozen_student_visual_audit', HERE / 'analyze.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    bindings, visual = module.load_inputs(project_root)
    receipt_path = project_root / '.runtime/ab_b_local_20261110/student_state_001/shard_01/ARCHIVE_ACCEPTANCE.json'
    accepted = json.loads(receipt_path.read_bytes())
    up = accepted['uploaded']
    assert accepted['contract_id'] == bindings['source_contract_id']
    assert accepted['compute']['kernel_id'] == 144438237 and accepted['compute']['version'] == 1
    assert accepted['provider_readback'] == up['provider_readback'] == 'FULL_BYTE_SHA256_PASS'
    assert up['file_id'] == '1azcEyxPHQM0kjkCLzvF-g1mk3mQkdy1D'
    assert {key: up[key] for key in ('bytes', 'sha256')} == {key: bindings['archive'][key] for key in ('bytes', 'sha256')}
    assert up['bytes'] <= 32 * 1024 ** 2
    remote = 'gdrive:doastra-ab-b-20261110/' + up['name']
    env = dict(os.environ)
    if proxy:
        env.update(HTTP_PROXY=proxy, HTTPS_PROXY=proxy)
    common = ['--contimeout', '10s', '--timeout', '30s', '--retries', '1', '--low-level-retries', '1', '--log-level', 'ERROR']
    started = time.monotonic()

    def read_rclone(args, timeout, limit):
        # Capture provider errors without echoing possible signed URLs.
        process = subprocess.run(['rclone', *args, *common], env=env, capture_output=True, timeout=timeout)
        if process.returncode != 0:
            raise RuntimeError('Bounded read transport failed; return code ' + str(process.returncode))
        if len(process.stdout) > limit:
            raise ValueError('Read response exceeds frozen bound')
        return process.stdout

    def metadata():
        item = json.loads(read_rclone(['lsjson', '--stat', remote], 45, 64 * 1024))
        assert item['ID'] == up['file_id'] and item['Size'] == up['bytes'] and not item['IsDir']
        return dict(file_id=item['ID'], bytes=item['Size'])

    before = metadata()
    raw = read_rclone(['cat', '--count', str(up['bytes'] + 1), remote], 90, up['bytes'])
    assert proof(raw) == {key: up[key] for key in ('bytes', 'sha256')}
    after = metadata()
    assert before == after
    fetch_elapsed = time.monotonic() - started
    answer = module.evaluate_archive(raw, bindings, visual)
    answer['root_execution'] = dict(observed_utc=datetime.now(timezone.utc).isoformat(),
                                   frozen_stage_sha256=sha256((HERE / 'FROZEN_001.json').read_bytes()).hexdigest(),
                                   archive_source=dict(file_id=up['file_id'], kernel_id=144438237, version=1),
                                   source_before_after=before, source_verified_twice=True,
                                   rclone_read_invocations=3, fetch_elapsed_seconds=fetch_elapsed,
                                   raw_archive_written_to_disk=False, scientific_replay=False)
    with output.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(answer, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({key: answer[key] for key in ('all_action', 'visual', 'paired', 'elapsed_seconds', 'root_execution')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project_root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--proxy', default='http://127.0.0.1:1089')
    args = parser.parse_args()
    execute(args.project_root, args.output, args.proxy)
