"""CPU validation only; redirect original005 tests into this task's report root."""
import contextlib
import io
import json
import time
import unittest
from . import integration as m, test_integration
from research.act_eval_suffix_kaggle_20261026.prospective_mainline005_diagnostics import test_diagnostics


def main():
    m.REPORT.mkdir(parents=True, exist_ok=True)
    test_diagnostics.REPORT = m.REPORT
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(module)
                               for module in (test_integration, test_diagnostics))
    output = io.StringIO()
    started = time.monotonic()
    with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
        result = unittest.TextTestRunner(stream=output, verbosity=2).run(suite)
    (m.REPORT / 'CPU_TESTS.txt').write_text(output.getvalue(), encoding='utf8')
    receipt = dict(status='CPU_PASS_NOT_LIVE_ADMISSION' if result.wasSuccessful() else 'CPU_FAIL',
        tests=result.testsRun, failures=len(result.failures), errors=len(result.errors),
        elapsed_seconds=time.monotonic()-started, provider_calls=0, model_calls=0, native_calls=0,
        real_inputs=['original004 frozen notebook', 'seven004 provider outputs',
                     'exact-version persisted-log response and source brackets', 'original RESTORE_PLAN_001'],
        sources={p.name:m.sha(p.read_bytes()) for p in Path(__file__).parent.glob('*.py')})
    (m.REPORT / 'VALIDATION.json').write_text(json.dumps(receipt, indent=2)+'\n', encoding='utf8')
    print(json.dumps(receipt))
    return 0 if result.wasSuccessful() else 1


from pathlib import Path
if __name__ == '__main__':
    raise SystemExit(main())
