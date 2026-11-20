"""Assemble a credential-free diagnostic packet from exact existing PI0 assets."""
import argparse
import json
from pathlib import Path
import shutil
from preflight import sha, verify_archive


def build(project, output):
    original = project / 'reports/pi0_min_train_20261021/SCIENCE_PLATFORM_PACKAGE_006.json'
    receipt = json.loads(original.read_text(encoding='utf8'))
    archive = project / receipt['path']
    count = verify_archive(archive, receipt)
    output.mkdir(parents=True, exist_ok=False)
    files = {
        'science_platform_006.tar': archive,
        'PLATFORM_RECEIPT.json': original,
        'SCIENCE_CONTRACT.json': project / 'plans/pi0_min_train_20261021/SCIENCE_NEXT_004.json',
        'HARDWARE.json': project / 'plans/pi0_min_train_20261021/HARDWARE_ADMISSION_PREFLIGHT_001.json',
        'preflight.py': Path(__file__).with_name('preflight.py'),
    }
    for name, source in files.items():
        shutil.copyfile(source, output / name)
    result = dict(status='CPU_DIAGNOSTIC_PACKET_ONLY', members_verified=count,
                  files={name: dict(bytes=(output/name).stat().st_size, sha256=sha(output/name)) for name in files},
                  credentials_included=False, training_entrypoint=False, gpu_enabled=False)
    (output/'PACKET.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf8')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a=p.parse_args()
    print(json.dumps(build(a.project.resolve(), a.output.resolve())))
