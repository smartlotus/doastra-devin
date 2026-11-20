"""Use the already qualified system CLI without changing the native wheel lock."""
from pathlib import Path
import subprocess
import sys


def system_runner(base,contract,system_python,runner=subprocess.run):
    base=Path(base).resolve();executable=Path(system_python).resolve()
    if not executable.is_absolute() or not executable.is_file():raise ValueError('Recorded provider interpreter is unavailable')
    script=(base/'source'/contract['storage']['source_file']).resolve()
    script.relative_to((base/'source').resolve())
    def invoke(command,**kwargs):
        if len(command)<3 or command[0]!=sys.executable or command[1]!='-B' or Path(command[2]).resolve()!=script:raise ValueError('Only the pinned public provider CLI may use system Python')
        return runner([str(executable),*command[1:]],**kwargs)
    return invoke
