"""Independent provider readback in a fresh CPU; no export, model or simulator."""
from pathlib import Path
import argparse
import io
import json
import os
import platform
import sys
import time

from common import read, write, sha, unpack


def main(base):
    base = Path(base).resolve(); config = read(base/'JOB_CONFIG.json')
    context = {k: config[k] for k in ('task_id', 'endpoint', 'notebook_uuid', 'source_packet_sha256',
                                    'pool_contract_id', 'collection_contract_id')}
    boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    if sys.platform != 'linux' or boot == config['producer_boot_id']:
        raise ValueError('A fresh independent Linux CPU is required')
    with (base/'READBACK_OWNER.claim').open('x') as stream: stream.write(str(os.getpid()))
    if sha(base/'SOURCE_PACKET.tar') != config['source_packet_sha256']:
        raise ValueError('Frozen reader packet differs')
    unpack(base/'SOURCE_PACKET.tar', base/'packet', 8*1024*1024)
    for name, expected in read(base/'packet/PACKET_MANIFEST.json').items():
        path = (base/'packet'/name).resolve(); path.relative_to(base/'packet')
        if path.stat().st_size != expected['bytes'] or sha(path) != expected['sha256']:
            raise ValueError('Reader packet member changed')
    sys.path.insert(0, str(base/'packet'))
    import drive_transport as public
    from research.pusht_dataset192_export_fix_20261023.boundary import WorkerBoundary
    from research.pusht_dataset192_export_fix_20261023.buffered_get_v6 import BufferedPartsAPI
    from research.pusht_dataset192_export_fix_20261023.recover_saved_v5 import read_and_extract
    from research.pusht_dataset192_export_fix_20261023.download import safe_trace
    from research.pusht_dataset192_export_fix_20261023.sharded import SCHEMA
    source = read(base/'packet/inputs/SOURCE_FINAL.json')
    released = read(base/'packet/inputs/SOURCE_CONTROLLER_FINAL.json')['release']
    if (released['status'] != 'RELEASE_CONFIRMED' or released['endpoint'] == config['endpoint']
            or released['absence_observed_epoch'] >= time.time()
            or sha(base/'packet/inputs/SOURCE_FINAL.json') != config['producer_final_sha256']):
        raise ValueError('Original producer must be closed and independent')
    access = base/'private/access.json'
    boundary_context = {k: context[k] for k in ('task_id', 'endpoint', 'notebook_uuid', 'source_packet_sha256')}
    audit_writes = 0
    def activation_probe(slot, request_id):
        nonlocal audit_writes
        store = public.Store(public.DriveAPI(public.ShortAuth(slot)), private=base/'private'/request_id)
        store.bind_namespace(read(base/'NAMESPACE.json'), 'mainline')
        path = base/(request_id+'_probe.json'); write(path, dict(boundary_context, request_id=request_id))
        result = store.put(path, 'mainline', 'data192-readback-'+config['notebook_uuid'][:8]+'-'+request_id,
                           sha(path), 4096)
        audit_writes += 1
        return result
    class StopAwareBoundary(WorkerBoundary):
        def ensure(self, **kwargs):
            if (base/'STOP').exists(): raise RuntimeError('Scoped STOP before next complete-object read')
            return super().ensure(**kwargs)
    boundary = StopAwareBoundary(base, boundary_context, activation_probe)
    from research.pusht_dataset192_cloud_readback_20261023.reader import verify_source
    ref = source['artifact']
    def plain_api(): return public.DriveAPI(public.ShortAuth(access))
    final = None
    try:
        proof = verify_source(source, plain_api, boundary, base, lambda: read(access)['access_token'])
        if any(name in sys.modules for name in ('mujoco', 'torch', 'tensorflow')):
            raise ValueError('Unexpected scientific runtime imported')
        final = dict(status='DATA192_FRESH_CPU_FULL_READBACK_AND_METADATA_PASS', full_readback=proof,
            artifact=ref, admission=source['compute_result']['receipt'], first_part_verified=True,
            producer_release=released, independent_CPU=True,
            actual_native_calls=0, actual_model_calls=0, actual_training_updates=0, original_objects_written=0)
    except Exception as exc:
        error = safe_trace(exc, read(access)['access_token'])
        write(base/'FAILURE.json', dict(error, first_part_verified=(base/'FIRST_PART_PREFLIGHT.json').exists(),
                                     original_objects_preserved=True, no_data_admission=True))
        final = dict(status='DATA192_FRESH_CPU_READBACK_INCOMPLETE', error_type=type(exc).__name__,
                     first_part_verified=(base/'FIRST_PART_PREFLIGHT.json').exists(), original_objects_written=0)
    final.update(context, remote_boot_id=boot, provider_small_activation_writes=audit_writes,
                 platform=dict(python=sys.version.split()[0], system=platform.system()),
                 completed_epoch=time.time())
    write(base/'FINAL.json', final)
    write(base/'STATE.json', dict(stage='CLOSED', status=final['status'], epoch=time.time()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--base', required=True)
    main(parser.parse_args().base)
