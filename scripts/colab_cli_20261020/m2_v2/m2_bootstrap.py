"""Stdlib-only persistent logging before importing the M1 controller."""
from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr
import os
import runpy
import sys
import time
import traceback

root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root))
directory = root / '.runtime/pusht_m2_collect_v2_20261021'
if sys.argv[1:2] == ['startup-probe']:
    directory = Path(sys.argv[2]).resolve()
    directory.relative_to((root / '.runtime').resolve())
directory.mkdir(parents=True, exist_ok=True)
with (directory / ('controller-' + str(os.getpid()) + '.log')).open('x', buffering=1, encoding='utf8') as log:
    with redirect_stdout(log), redirect_stderr(log):
        print('M2_BOOTSTRAP_START', time.time(), os.getpid(), flush=True)
        os.environ['M2_BOOTSTRAP_LOGGED'] = '1'
        try:
            runpy.run_module('scripts.colab_cli_20261020.m2_v2.m2_control', run_name='__main__')
        except BaseException:
            traceback.print_exc()
            raise
