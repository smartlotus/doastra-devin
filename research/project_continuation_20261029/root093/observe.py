"""Root bounded, read-only resource observation; no submission or retry."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import json
import subprocess

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'reports/project_status_20261029/continuation093'


def capture(name, command, timeout=60):
    observed = datetime.now(timezone.utc).isoformat()
    try:
        completed = subprocess.run(command, cwd=ROOT, capture_output=True,
                                   text=True, encoding='utf8', errors='replace', timeout=timeout)
        result = dict(observed=observed, command=command, exit_code=completed.returncode,
                      stdout=completed.stdout, stderr=completed.stderr)
    except subprocess.TimeoutExpired:
        result = dict(observed=observed, command=command, observation_timeout=True,
                      task_terminal_inferred=False)
    with (OUT / (name + '.json')).open('x', encoding='utf8') as stream:
        json.dump(result, stream, indent=2)
    return dict(name=name, exit_code=result.get('exit_code'),
                observation_timeout=result.get('observation_timeout', False))


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    python = str(ROOT / '.runtime/kaggle_adapter_20261024/venv/Scripts/python.exe')
    linux_root = '/mnt/c/Users/28389/Desktop/doastraforgpt'
    tasks = [
        ('KAGGLE_QUOTA', [python, '-B', '-m', 'research.kaggle_adapter_20261024.account']),
        ('COLAB_SESSIONS', ['wsl.exe', '-d', 'Ubuntu-24.04', '--cd', linux_root,
            '--exec', linux_root + '/.runtime/colab_cli_20261020/venv/bin/python', '-B',
            linux_root + '/scripts/colab_cli_20261020/cli.py', 'sessions']),
        ('LOCAL_SNAPSHOT', ['powershell.exe', '-NoProfile', '-NonInteractive', '-Command',
            "$d=Get-CimInstance Win32_LogicalDisk -Filter \"DeviceID='C:'\"; "
            "$p=Get-CimInstance Win32_Process | Where-Object {$_.Name -match '^(python|pythonw|wsl).*'} "
            "| Select-Object ProcessId,ParentProcessId,Name,CreationDate,CommandLine; "
            "@{observed=(Get-Date -Format o);free=$d.FreeSpace;processes=$p}|ConvertTo-Json -Depth 5"]),
    ]
    with ThreadPoolExecutor(max_workers=3) as pool:
        print(json.dumps(list(pool.map(lambda task: capture(*task), tasks))))
