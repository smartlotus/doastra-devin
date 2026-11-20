"""Small exact cold package; large existing inputs remain provider references."""
from pathlib import Path
import argparse
import json
import shutil
import tarfile
from .portable_unit.manifest import atomic, digest, read, sha
from .portable_unit.formal_identity import contract

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]


def build(output, freeze=False):
    output = Path(output).resolve(); output.relative_to(PROJECT)
    m = read(HERE/'manifest.json'); c = contract(HERE, m)
    output.mkdir(parents=True, exist_ok=False); packet = output/'packet'; packet.mkdir()
    for name, spec in c['input_assets'].items():
        if name == m['runtime']['backbone']: continue
        target = packet/'formal'/name; target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(HERE/name, target)
    shutil.copyfile(HERE/'FORMAL_EXECUTION_CONTRACT.json', packet/'formal/FORMAL_EXECUTION_CONTRACT.json')
    if freeze:
        m = dict(m, status='BUDGET_FROZEN')
        m['contract_id'] = digest({k:v for k,v in m.items() if k != 'contract_id'})
    atomic(packet/'formal/manifest.json', m)
    for name in ('sharded.py', 'download.py'):
        relative = Path('research/pusht_dataset192_export_fix_20261023')/name
        target = packet/relative; target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PROJECT/relative, target)
    inventory = {p.relative_to(packet).as_posix():dict(bytes=p.stat().st_size, sha256=sha(p))
                 for p in sorted(packet.rglob('*')) if p.is_file()}
    atomic(packet/'PACKET_MANIFEST.json', inventory)
    archive = output/'SOURCE_PACKET.tar'
    with tarfile.open(archive, 'x', format=tarfile.PAX_FORMAT) as tf:
        for path in sorted(packet.rglob('*')):
            if not path.is_file(): continue
            info = tarfile.TarInfo(path.relative_to(packet).as_posix())
            info.size, info.mode, info.mtime = path.stat().st_size, 0o600, 0
            with path.open('rb') as source: tf.addfile(info, source)
    if archive.stat().st_size > 4*1024**2: raise ValueError('Source packet exceeds qualified bootstrap size')
    result = dict(status='PACKET_FROZEN_HOST_ADMISSION_REQUIRED' if freeze else 'COLD_PACKET_PREPARED_NOT_ADMITTED',
        source_packet_path=archive.relative_to(PROJECT).as_posix(), source_packet_sha256=sha(archive),
        bytes=archive.stat().st_size, training_contract_id=c['contract_id'],
        deployment_manifest_sha256=sha(packet/'formal/manifest.json'),
        large_inputs_excluded=['dataset TAR', 'environment wheelhouse', 'backbone'], VM_calls=0)
    atomic(output/'PREPARED.json', result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--output', required=True); p.add_argument('--freeze', action='store_true')
    a=p.parse_args(); print(json.dumps(build(a.output, a.freeze), indent=2))
