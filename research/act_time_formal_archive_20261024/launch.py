"""Start this formal36 controller through the existing independent Windows guard."""
from pathlib import Path
import sys
from research.act_time_20261021.formal_ledger import durable_new
from .host_admission import validate,ROOT


def launch(binding,ticket):
    b,_,_=validate(binding,ticket)
    if Path(b['run_dir']).exists():raise FileExistsError('Original run already exists; no redispatch')
    from scripts.colab_maintenance_20261021.runtime.windows_guard_v1 import launch as start
    command=[sys.executable,'-B','-m','research.act_time_formal_archive_20261024.host',
        '--binding',str(Path(binding).resolve()),'--ticket',str(Path(ticket).resolve())]
    spec=dict(run=b['run_dir'],controller_command=command,closeout_command=command+['--closeout'],cwd=str(ROOT),
        credential_path=b['access_path'],stop_path=str(Path(b['run_dir'])/'STOP'),
        safety_reserve_seconds=600,stop_grace_seconds=300,closeout_timeout_seconds=120)
    path=Path(binding).with_name('ACT_TIME_GUARD_SPEC.json');durable_new(path,spec)
    return start(path)
