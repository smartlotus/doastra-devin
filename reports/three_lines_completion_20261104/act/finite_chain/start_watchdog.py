"""Detach the ACT watchdog from this chat."""
import subprocess
import sys
from pathlib import Path

ROOT = Path('C:/Users/28389/Desktop/doastraforgpt')
HERE = ROOT / 'reports/three_lines_completion_20261104/act/finite_chain'
OUT = HERE / 'watchdog'
OUT.mkdir(exist_ok=True)

command = [sys.executable, '-B', str(HERE / 'watch_continue.py')]
with (OUT / 'stdout.private').open('ab') as out, (OUT / 'stderr.private').open('ab') as err:
    child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                             close_fds=True, creationflags=subprocess.DETACHED_PROCESS |
                             subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_BREAKAWAY_FROM_JOB)
print(child.pid)
