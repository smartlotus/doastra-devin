"""Freeze the next B1 model's cold execution closure, without cloud effects."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[2]
BASE_INDEX_SHA = 'ed55e103986226863df0b33f556b31f19338c481947544a49f75f3253660a370'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stage(destination):
    destination = Path(destination).resolve()
    destination.relative_to(ROOT)
    prior = ROOT / '.runtime/b1_remaining_20261024/integration002'
    index_path = prior / 'SOURCE_INDEX.json'
    if sha(index_path) != BASE_INDEX_SHA:
        raise ValueError('Verified predecessor integration index required')
    index = json.loads(index_path.read_bytes())
    # Validate the entire old closure before creating the new package.
    for relative, row in index['sources'].items():
        source = (prior / 'package' / relative).resolve()
        source.relative_to(prior / 'package')
        if source.stat().st_size != row['size_bytes'] or sha(source) != row['sha256']:
            raise ValueError('Prior integration member differs: ' + relative)
    destination.mkdir(parents=True, exist_ok=False)
    package = destination / 'package'
    package.mkdir()
    for relative in index['sources']:
        target = package / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((prior / 'package' / relative).read_bytes())
    names = ('cold_start', 'cloud_entry', 'runtime', 'deployment', 'job_launcher', 'failure_archive')
    overlays = {f'research/b1_formal30_20261024/{name}.py': Path(__file__).parent / (name + '.py')
                for name in names}
    for name in ('completed_prefix', 'deployment', 'training_sequence', 'model_export',
                 'train_export_sequence', 'training_delivery', 'failure_archive'):
        overlays[f'research/b1_remaining_20261024/{name}.py'] = Path(__file__).parent / (name + '.py')
    overlays['cubeplace_unit/worker.py'] = Path(__file__).parent / 'worker.py'
    for relative, source in overlays.items():
        target = package / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
        index['sources'][relative] = dict(source=source.relative_to(ROOT).as_posix(),
                                         sha256=sha(target), size_bytes=target.stat().st_size)
        if relative.startswith('research/'):
            index['b1_integration_source_sha256'][relative] = sha(target)
    index['successor_revision'] = dict(task_id='B1-NEXT-PAIRED120-20261024',
        prior_index_sha256=BASE_INDEX_SHA, overlays=sorted(overlays),
        original_run_reopened=False, allocation_admitted=False)
    new_index = destination / 'SOURCE_INDEX.json'
    new_index.write_text(json.dumps(index, indent=2) + '\n', encoding='utf-8')
    code = """
import sys,json,pathlib
sys.path.insert(0,sys.argv[1])
from research.b1_formal30_20261024 import cold_start,cloud_entry,runtime,deployment,job_launcher,failure_archive
from research.b1_remaining_20261024 import train_export_sequence,training_delivery,model_export
assert cloud_entry.TASK == deployment.TASK == 'B1-NEXT-PAIRED120-20261024'
d=json.loads(pathlib.Path(sys.argv[2]).read_text())
runtime.verify_integration_sources(sys.argv[1],{'assets':[dict(relative_path=k,sha256=v['sha256']) for k,v in d['sources'].items()],'runtime':{'b1_integration_source_sha256':d['b1_integration_source_sha256']}})
assert train_export_sequence.create is runtime.create
assert training_delivery.create is runtime.create
assert model_export.MODEL == 'dose120_seed886101'
print('NEXT_MODEL_EXECUTION_COLD_IMPORT_PASS')
"""
    result = subprocess.run([sys.executable, '-I', '-B', '-c', code, str(package), str(new_index)],
                            cwd=package, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError('Cold closure failed: ' + result.stderr[-2500:])
    archive = destination / 'SOURCE_PACKET.tar'
    with tarfile.open(archive, 'x') as tf:
        for relative, row in sorted(index['sources'].items()):
            source = package / relative
            if sha(source) != row['sha256'] or source.stat().st_size != row['size_bytes']:
                raise ValueError('Staged member changed during cold verification')
            tf.add(source, arcname=relative, recursive=False)
    receipt = dict(status='NEXT_MODEL_COLD_EXECUTION_VERIFIED_NOT_ADMITTED',
        members=len(index['sources']), bytes=archive.stat().st_size, sha256=sha(archive),
        source_index_sha256=sha(new_index), stdout=result.stdout.strip(),
        cloud_calls=0, model_calls=0, remaining='Host readback, publication and admission')
    (destination / 'PREPARED.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    return receipt


if __name__ == '__main__':
    print(json.dumps(stage(sys.argv[1])))
