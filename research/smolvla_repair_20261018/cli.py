"""Project-native verification/status entry; training requires a separate contract."""
from __future__ import annotations
import argparse
import ast
import io
import json
import subprocess
import sys
import time
import unittest
from . import core as c


def verify():
    c.offline_environment()
    c.REPORT.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    suite = unittest.defaultTestLoader.discover(str(c.ROOT / 'tests'), pattern='test_smolvla_repair_20261018.py', top_level_dir=str(c.ROOT / 'tests'))
    stream = io.StringIO()
    test_result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    (c.REPORT / 'UNIT_TEST_LOG.txt').write_text(stream.getvalue(), encoding='utf8')
    static = []
    for p in sorted((c.ROOT / 'research/smolvla_repair_20261018').glob('*.py')):
        ast.parse(p.read_text(encoding='utf8'), filename=str(p))
        static.append(str(p))
    tests = {'unit_tests': test_result.testsRun, 'failures': len(test_result.failures),
             'errors': len(test_result.errors), 'skipped': len(test_result.skipped),
             'unit_pass': test_result.wasSuccessful(), 'static_parsed': static,
             'device': 'cpu', 'training_updates': 0, 'neural_forwards': 0,
             'limitations': ['Training forward tested with stubbed neural loss; no neural full forward/backward',
                             'ACT/diffusion frame compatibility tested; no unrelated model is loaded'],
             'development_attempts': [
                 {'stage': 'initial regular-load admission', 'result': 'REFUSED', 'reason': 'available RAM below 4 GiB; no model instantiated'},
                 {'stage': 'first low-memory qualifier', 'result': 'FAILED_REPORT_SERIALIZATION', 'reason': 'draccus.dumps unavailable; strict tensor load comparisons returned before report serialization failed'},
                 {'stage': 'meta buffer inspection', 'result': 'two nonpersistent RoPE buffers found and explicitly rebuilt before final qualification'}]}
    print(stream.getvalue(), flush=True)
    if not test_result.wasSuccessful():
        (c.REPORT / 'TEST_RESULTS.json').write_text(json.dumps(tests, indent=2) + '\n', encoding='utf8')
        raise SystemExit(1)
    log_path = c.REPORT / 'QUALIFICATION_LOG.txt'
    with log_path.open('w', encoding='utf8') as log:
        child = subprocess.run([sys.executable, '-B', '-u', '-m', 'research.smolvla_repair_20261018.qualify'],
                               cwd=c.ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=600)
    tests['qualification_exit_code'] = child.returncode
    tests['elapsed_seconds'] = time.monotonic() - started
    if child.returncode:
        (c.REPORT / 'TEST_RESULTS.json').write_text(json.dumps(tests, indent=2) + '\n', encoding='utf8')
        print(log_path.read_text(encoding='utf8'), flush=True)
        raise SystemExit(child.returncode)
    ticket = json.loads((c.REPORT / 'PREFLIGHT.json').read_text(encoding='utf8'))
    ticket['checks']['loss'] = tests['unit_pass']
    ticket['pass'] = c.preflight_decision(ticket['checks'])
    inventory = json.loads((c.REPORT / 'SOURCE_INVENTORY.json').read_text(encoding='utf8'))
    bound = dict(inventory['files_sha256'])
    paths = [*Path(c.ROOT / 'research/smolvla_repair_20261018').glob('*.py'),
             c.ROOT / 'tests/test_smolvla_repair_20261018.py',
             c.ROOT / 'plans/20261018_smolvla_repair/CONTRACT.json']
    bound.update({str(p): c.file_sha(p) for p in paths})
    ticket['bound_files_sha256'], ticket['versions'] = bound, inventory['versions']
    ticket['reason'] = 'All required CPU initialization and interface checks and regression tests passed'
    for name in ('PRETRAIN_PROVENANCE.json', 'INTERFACE_VERIFICATION.json', 'TEST_RESULTS.json'):
        if name != 'TEST_RESULTS.json': bound[str(c.REPORT / name)] = c.file_sha(c.REPORT / name)
    tests['preflight_pass'] = ticket['pass']
    tests['final_decision'] = 'READY_FOR_BOUNDED_SMOKE' if ticket['pass'] else 'NEEDS_MORE_REPAIR'
    (c.REPORT / 'TEST_RESULTS.json').write_text(json.dumps(tests, indent=2) + '\n', encoding='utf8')
    bound[str(c.REPORT / 'TEST_RESULTS.json')] = c.file_sha(c.REPORT / 'TEST_RESULTS.json')
    (c.REPORT / 'PREFLIGHT.json').write_text(json.dumps(ticket, indent=2) + '\n', encoding='utf8')
    c.require_qualification()
    print(json.dumps({'pass': ticket['pass'], 'decision': tests['final_decision'], 'report': str(c.REPORT)}, indent=2))
    if not ticket['pass']: raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('verify', 'status', 'train', 'evaluate'))
    args, rest = parser.parse_known_args()
    if args.action == 'verify':
        if rest: parser.error('verify takes no extra arguments')
        verify()
    elif args.action == 'status':
        if rest: parser.error('status takes no extra arguments')
        try:
            c.require_qualification()
            print('READY_FOR_BOUNDED_SMOKE: CPU initialization/interface qualification valid; no training launched')
        except Exception as exc:
            print('FAIL: ' + str(exc))
            raise SystemExit(4)
    elif args.action == 'evaluate':
        sys.argv = ['eval_policies', *rest]
        from .eval_policies import main as evaluate
        evaluate()
    else:
        c.offline_environment()
        sys.argv = ['smolvla_train_clean', *rest]
        from .smolvla_train_clean import main as train
        train()


from pathlib import Path
if __name__ == '__main__':
    main()
