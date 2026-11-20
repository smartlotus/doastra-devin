"""Freeze a small independent reader packet; no credentials or provider calls."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import tarfile

ROOT = Path(__file__).resolve().parents[2]
SCOPE = ROOT/'reports/project_review_merged_20261021/DATA192_INDEPENDENT_CPU_READBACK_SCOPE_20261023.json'


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path): return json.loads(Path(path).read_bytes())
def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf8') as stream: json.dump(value, stream, indent=2); stream.write('\n')


def build(output, *, binding_path=None):
    output = Path(output).resolve(); output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False); packet = output/'packet'; packet.mkdir()
    parent = read(ROOT/'plans/pusht_dataset192_cloud_20261022/HOST_BINDING_GZIP32K_RUN004_20261023.json')
    scope = read(SCOPE)
    if scope['task_id'] != 'DATA192-INDEPENDENT-READBACK-CPU-01' or scope['finite_work']['new_CPU_assignments_max'] != 1:
        raise ValueError('Explicit independent CPU scope differs')
    names = ['download.py', 'boundary.py', 'sharded.py', 'recover_saved_v5.py', 'readback_boundary.py', 'buffered_get_v6.py']
    sources = list(Path(__file__).parent.glob('*.py'))
    sources += [ROOT/'research/pusht_dataset192_export_fix_20261023'/name for name in names]
    sources += [ROOT/'research/pusht_dataset192_cloud_20261022/common.py']
    for source in sources:
        target = packet/source.relative_to(ROOT); target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    shutil.copyfile(ROOT/parent['drive_transport_path'], packet/'drive_transport.py')
    inputs = packet/'inputs'; inputs.mkdir()
    source_final = ROOT/'reports/pusht_dataset192_cloud_20261022/run004/REMOTE_FINAL.json'
    source_terminal = source_final.with_name('CONTROLLER_FINAL.json')
    shutil.copyfile(source_final, inputs/'SOURCE_FINAL.json')
    shutil.copyfile(source_terminal, inputs/'SOURCE_CONTROLLER_FINAL.json')
    inventory = {p.relative_to(packet).as_posix(): dict(bytes=p.stat().st_size, sha256=sha(p))
                 for p in sorted(packet.rglob('*')) if p.is_file()}
    write(packet/'PACKET_MANIFEST.json', inventory)
    archive = output/'SOURCE_PACKET.tar'
    with tarfile.open(archive, 'x') as stream:
        for p in sorted(packet.rglob('*')):
            if p.is_file(): stream.add(p, arcname=p.relative_to(packet).as_posix(), recursive=False)
    source = read(source_final)
    b = dict(parent)
    task = scope['task_id']; report = ROOT/'reports/pusht_dataset192_cloud_readback_20261023'
    b.update(schema='data192.independent-readback.host.v1', scope=task, scientific_task_id=task,
        run_dir=str(report/'run001'), private_dir=str(report/'.private/run001'),
        alias='data192-independent-readback-cpu-001',
        initial_access_generation=str(report/'.private/initial/initial_generation.json'),
        access_path=str(report/'.private/initial/active_access.json'),
        access_projection=str(report/'.private/initial/active_access.json'),
        source_packet_path=archive.relative_to(ROOT).as_posix(), source_packet_sha256=sha(archive),
        source_final_path=source_final.relative_to(ROOT).as_posix(),
        source_controller_final_path=source_terminal.relative_to(ROOT).as_posix(),
        authority_scope=SCOPE.relative_to(ROOT).as_posix(), authority_scope_sha256=sha(SCOPE),
        independent_verification_location='FRESH_CLOUD_CPU_AFTER_ORIGINAL_RELEASE',
        original_scientific_source_packet_sha256=source['source_packet_sha256'])
    b['job_config'] = dict(task_id=task, artifact=source['artifact']['artifact'],
        producer_boot_id=source['remote_boot_id'], producer_final_sha256=sha(source_final),
        producer_release_sha256=sha(source_terminal),
        pool_contract_id=source['pool_contract_id'], collection_contract_id=source['collection_contract_id'])
    b['bootstrap'] = {name: (Path(__file__).parent/name).relative_to(ROOT).as_posix()
                      for name in ('cloud_job.py', 'job_launcher.py', 'small_bundle.py')}
    b['bootstrap'].update({'common.py': 'research/pusht_dataset192_cloud_20261022/common.py',
        'bootstrap_packet.py': 'research/pusht_dataset192_export_fix_20261023/bootstrap_packet.py',
        'NAMESPACE.json': b['namespace_path']})
    b['auth_preparation'] = dict(initial='S immutable generation copied by original owner',
        route='Freeze existing process route for both S and GET',
        renewal='Existing complete-object exchange; normal required refresh only',
        initial_minimum=2700, force_refresh=False)
    current = dict(parent['source_sha256'])
    for source_path in sources + [SCOPE, source_final, source_terminal,
              ROOT/'research/pusht_dataset192_mainline_recovery_v7_20261023/route.py']:
        current[source_path.relative_to(ROOT).as_posix()] = sha(source_path)
    b['source_sha256'] = current
    if binding_path is not None:
        binding_path = Path(binding_path).resolve()
        binding_path.relative_to(ROOT/'plans/pusht_dataset192_cloud_readback_20261023')
        write(binding_path, b)
    receipt = dict(status='INDEPENDENT_CPU_PACKET_PREPARED_NOT_RUN', source_packet=str(archive),
        bytes=archive.stat().st_size, sha256=sha(archive), members=len(inventory),
        binding=b, VM_calls=0, source_objects_written=0)
    write(output/'PREPARED.json', receipt)
    return receipt


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--output', required=True); p.add_argument('--binding')
    a = p.parse_args(); result = build(a.output, binding_path=a.binding)
    print(json.dumps({k: result[k] for k in ('status', 'bytes', 'sha256', 'members')}))
