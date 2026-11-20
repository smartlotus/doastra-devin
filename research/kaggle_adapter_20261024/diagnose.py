"""Bounded hardware/package diagnosis, without dependency mutation."""
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys


def main():
    report = {'python': platform.python_version(), 'executable': sys.executable,
              'nvidia_smi': shutil.which('nvidia-smi'),
              'device_files': [str(p) for p in Path('/dev').glob('nvidia*')],
              'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
              'scientific_queries': 0, 'optimizer_steps': 0}
    try:
        r = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total',
                            '--format=csv,noheader'], capture_output=True, text=True, timeout=30)
        report['smi_returncode'] = r.returncode
        report['smi_output'] = r.stdout[:4000]
        report['smi_error'] = r.stderr[:1000]
    except Exception as exc:
        report['smi_exception'] = type(exc).__name__
    for name in ['torch', 'torchvision', 'numpy']:
        try:
            dist = importlib.metadata.distribution(name)
            report[name] = {'version': dist.version, 'path': str(dist.locate_file(''))}
        except importlib.metadata.PackageNotFoundError:
            report[name] = None
    try:
        import torch
        report['torch_file'] = torch.__file__
        report['torch_cuda'] = torch.version.cuda
        report['cuda_available'] = torch.cuda.is_available()
    except Exception as exc:
        report['torch_exception'] = type(exc).__name__
    Path('/kaggle/working/DIAGNOSIS.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == '__main__':
    main()
