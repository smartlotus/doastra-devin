"""Stdlib-only persistent logging before importing the M1 controller."""
from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr
import os
import json
import runpy
import sys
import time
import traceback

root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root))
directory = root / '.runtime/pusht_m2_collect_v4_20261021'
if sys.argv[1:2] in (['startup-probe'], ['owner-probe']):
    directory = Path(sys.argv[2]).resolve()
    directory.relative_to((root / '.runtime').resolve())
directory.mkdir(parents=True, exist_ok=True)
with (directory / ('controller-' + str(os.getpid()) + '.log')).open('x', buffering=1, encoding='utf8') as log:
    with redirect_stdout(log), redirect_stderr(log):
        print('M2_BOOTSTRAP_START', time.time(), os.getpid(), flush=True)
        owner_probe = sys.argv[1:2] == ['owner-probe']
        if sys.argv[1:2] == ['launch'] or owner_probe:
            # Durable identity before importing code that can reach a paid API.
            from scripts.colab_cli_20261020.m2_v4.owner_identity import identity as process_identity
            identity = dict(process_identity(os.getpid()), observed_wall=time.time(),
                            role='M2_PERSISTENT_PREALLOCATION_OWNER')
            with (directory/'LAUNCHER_OWNER.json').open('x',encoding='utf8') as owner:
                json.dump(identity,owner);owner.flush();os.fsync(owner.fileno())
        if owner_probe:
            time.sleep(5)  # Bounded local lifecycle verification; never a VM/API call.
            sys.argv=[sys.argv[0],'startup-probe']
        os.environ['M2_BOOTSTRAP_LOGGED'] = '1'
        try:
            runpy.run_module('scripts.colab_cli_20261020.m2_v4.m2_control', run_name='__main__')
        except BaseException:
            traceback.print_exc()
            raise
