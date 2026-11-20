"""Explicit reviewed-module import path for the isolated cloud archive runner."""

COMMAND='python3 -I -B -c "import runpy,sys; from pathlib import Path; sys.path.insert(0,str(Path.cwd().resolve())); runpy.run_path(\'cloud_worker.py\',run_name=\'__main__\')"'


def repaired_workflow(original):
    old=b'run: python3 -I -B cloud_worker.py'
    if original.count(old)!=1:raise ValueError('Exact reviewed native publisher command required')
    return original.replace(old,('run: '+COMMAND).encode())
