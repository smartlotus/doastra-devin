"""Independent host acceptance for the next model; never releases a VM."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile

CAP = 513 * 1024**2
PARENT = '1CnEC9iU0jTBs3N4kvNfa7PUC-SujCSTh'
MODEL = 'dose120_seed886101'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def accept(final, started, ended, context):
    if context.get('task_id') != 'B1-NEXT-PAIRED120-20261024':
        raise ValueError('Exact next-model task required')
    if any(final.get(k) != v for k, v in context.items()):
        raise ValueError('Final cloud identity differs')
    owner = {k: started[k] for k in ('pid', 'start_ticks', 'boot_id')}
    tree = final.get('child_tree', {})
    if (ended.get('child') != owner or final.get('child_exit') != ended
            or ended.get('stdout_closed') is not True or ended.get('exit_code') != 0
            or tree.get('original_child') != owner or tree.get('process_group') != started['process_group']
            or tree.get('members') != [] or tree.get('status') != 'EXACT_CHILD_PROCESS_GROUP_EMPTY'):
        raise ValueError('Original successful child and closed group required')
    if (final.get('status') != 'B1_NEXT_MODEL_PROVIDER_SAVED_GROUP_CLOSED'
            or final.get('actual_formal_updates') != 10000 or final.get('qualification_updates') != 3
            or final.get('development_episodes') != 0 or final.get('release_eligible') is not False):
        raise ValueError('Exact finite training/export outcome required')
    delivery = final['training_delivery']
    if (delivery.get('status') != 'NEXT_MODEL_OUTPUTS_PROVIDER_VERIFIED'
            or delivery.get('model_id') != MODEL or delivery.get('formal_optimizer_updates') != 10000
            or delivery.get('qualification_optimizer_updates') != 3 or delivery.get('development_episodes') != 0
            or delivery.get('historical_formal_updates_not_charged_here') != 10000
            or any(delivery.get(k) != v for k, v in context.items())):
        raise ValueError('Training delivery identity/accounting differs')
    ref = delivery['provider']
    if (ref.get('line') != 'b1' or ref.get('parent_id') != PARENT
            or ref.get('tier') != 'PROVIDER_API_FULL_BYTE_SHA256_READBACK' or not ref.get('file_id')
            or type(ref.get('bytes')) is not int or not 0 < ref['bytes'] <= CAP
            or not isinstance(ref.get('sha256'), str) or len(ref['sha256']) != 64):
        raise ValueError('Bound output provider proof required')
    return ref


def validate_archive(path, delivery):
    path = Path(path)
    ref = delivery['provider']
    if path.stat().st_size != ref['bytes'] or sha(path) != ref['sha256']:
        raise ValueError('Independent downloaded bytes differ from provider reference')
    with tarfile.open(path) as tf:
        members = tf.getmembers()
        if len({m.name for m in members}) != len(members) or sum(m.size for m in members) > CAP:
            raise ValueError('Archive membership/capacity differs')
        for m in members:
            p = PurePosixPath(m.name)
            if not m.isfile() or p.is_absolute() or '..' in p.parts or '\\' in m.name or ':' in m.name:
                raise ValueError('Unsafe archive member')
        summary = json.load(tf.extractfile('SUMMARY.json'))
        expected = {k: v for k, v in delivery.items() if k not in ('status', 'provider')}
        if (summary.get('status') != 'NEXT_MODEL_CLOSED_OUTPUTS_NOT_YET_PROVIDER_VERIFIED'
                or {k: v for k, v in summary.items() if k != 'status'} != expected):
            raise ValueError('Archived summary differs from original delivery')
        included = summary['included']
        if set(included) | {'SUMMARY.json'} != {m.name for m in members}:
            raise ValueError('Unlisted or missing output member')
        for name, row in included.items():
            m = tf.getmember(name)
            h = hashlib.sha256()
            with tf.extractfile(m) as f:
                for chunk in iter(lambda: f.read(1024**2), b''):
                    h.update(chunk)
            if m.size != row['bytes'] or h.hexdigest() != row['sha256']:
                raise ValueError('Archived member digest differs: ' + name)
        training = json.load(tf.extractfile('TRAINING_RESULT.json'))
        exported = json.load(tf.extractfile('first_inference.EXPORT.json'))
        if training != summary['training'] or exported != summary['inference']:
            raise ValueError('Original training/export evidence differs')
        provider = training['provider']
        if (training.get('model_id') != MODEL
                or training.get('status') != 'NEXT_FORMAL10000_COMPLETE_EXPORT_PENDING'
                or training.get('formal_optimizer_updates') != 10000
                or training.get('qualification_optimizer_updates') != 3
                or provider.get('status') != 'B1_FULL_STATE_PROVIDER_VERIFIED'
                or provider.get('step') != 10000 or provider.get('line') != 'b1'
                or provider.get('tier') != 'PROVIDER_API_FULL_BYTE_SHA256_READBACK'
                or not provider.get('file_id')
                or exported.get('model') != dict(id=MODEL, dose=120, seed=886101)
                or exported.get('status') != 'NEXT_FIXED10000_INFERENCE_EXPORTED_EVALUATION_PENDING'
                or exported.get('provider_checkpoint') != provider):
            raise ValueError('Fixed model and full-state checkpoint identity differs')
        inference = included['first_inference.tar.gz']
        if inference != {k: exported[k] for k in ('bytes', 'sha256')}:
            raise ValueError('Original compressed inference bytes differ')
    return dict(status='NEXT_MODEL_OUTPUT_ARCHIVE_INDEPENDENTLY_VERIFIED', model_id=MODEL,
                formal_optimizer_updates=10000, qualification_optimizer_updates=3,
                development_episodes=0, release_eligible=False,
                release_requires='Current original VM process-group check')
