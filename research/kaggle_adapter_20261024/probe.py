"""Bounded Kaggle GPU smoke test; no project models, data, or credentials."""
import json
import platform
from pathlib import Path


def main():
    import torch
    report = {'python': platform.python_version(), 'torch': torch.__version__,
              'cuda_version': torch.version.cuda, 'cuda_available': torch.cuda.is_available(),
              'device_count': torch.cuda.device_count(), 'optimizer_steps': 0,
              'scientific_queries': 0}
    if torch.cuda.is_available():
        report['device_name'] = torch.cuda.get_device_name(0)
        x = torch.arange(16, device='cuda', dtype=torch.float32)
        report['cuda_sum'] = float(x.sum().cpu())
        report['passed'] = report['cuda_sum'] == 120.0
    else:
        report['passed'] = False
    Path('/kaggle/working/PROBE_RESULT.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == '__main__':
    main()
