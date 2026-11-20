"""Local B1 archive intake; no extraction, provider, model or simulation calls."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def receive(archive, acceptance, expected_acceptance_sha, *, registration=None):
    """Verify actual formal-student ABI without recomputing scientific stages."""
    archive, acceptance = Path(archive), Path(acceptance)
    registration = registration or dict(root=941001, split='development',
        model=dict(id='dose30_seed886101',dose=30,seed=886101), formal_updates=10000)
    need(sha(acceptance) == expected_acceptance_sha, 'ACCEPTANCE_IDENTITY')
    accepted = json.loads(acceptance.read_bytes())
    need(accepted['status'] == 'FIRST_STUDENT_PROVIDER_AND_GROUP_VERIFIED'
         and accepted['actual_group_check'] is True
         and accepted['release']['status'] == 'RELEASE_CONFIRMED', 'CLOSED_PROVIDER_SOURCE_REQUIRED')
    final = accepted['final']
    need(final['status'] == 'B1_STUDENT_PROVIDER_SAVED_GROUP_CLOSED', 'FINAL_SOURCE_STATUS')
    for key in ('endpoint', 'notebook_uuid'):
        need(accepted[key] == final[key] == accepted['release'][key], 'RELEASE_IDENTITY')
    proof = accepted['provider']
    need(proof == final['student_delivery']['provider']
         and proof['tier'] == 'PROVIDER_API_FULL_BYTE_SHA256_READBACK', 'PROVIDER_BINDING')
    need(archive.stat().st_size == proof['bytes'] and sha(archive) == proof['sha256']
         == accepted['independent_archive_sha256'], 'ARCHIVE_BYTES')
    with tarfile.open(archive) as tf:
        members = tf.getmembers()
        names = [m.name for m in members]
        need(len(names) == len(set(names)), 'DUPLICATE_ARCHIVE_MEMBER')
        need(all(m.isfile() and not PurePosixPath(m.name).is_absolute()
                 and '..' not in PurePosixPath(m.name).parts and '\\' not in m.name
                 and ':' not in m.name for m in members), 'UNSAFE_ARCHIVE_MEMBER')
        need(sum(m.size for m in members) <= 160*1024**2, 'ORIGINAL_ARCHIVE_CAP')
        hashes = {}
        def raw(name):
            stream = tf.extractfile(name)
            need(stream is not None, 'MISSING_SOURCE_MEMBER')
            content = stream.read()
            hashes[name] = dict(bytes=len(content), sha256=hashlib.sha256(content).hexdigest())
            return content
        def read(name):
            return json.loads(raw(name))
        scope = read('NATIVE_CONTRACT.json')
        row = read('native/episode.json')
        commit = read('native/COMMITTED.json')
        audit = read('native/AUDIT.json')
        worker = read('native/WORKER_RESULT.json')
        result = read('student_delivery/RESULT.json')
        end = read('cold_children/STUDENT_NATIVE/EXIT.json')
        owner = read('cold_children/STUDENT_NATIVE/OWNER.json')
        training = read('TRAINING_RESULT.json')
        export = read('first_inference.EXPORT.json')
        raw('native/trace.npz')  # Only checksum. Never decode/reanalyse old arrays.
        need(end['exit_code'] == 0 and end['stdout_closed'] is True
             and end['child'] == owner, 'ORIGINAL_CHILD_CLOSURE')
        need(worker['status'] == 'STUDENT_TRACE_COMMITTED' and worker['error'] is None
             and worker['calls']['unknown'] is False, 'UNKNOWN_CANNOT_BECOME_FAILURE_OR_SUCCESS')
        need(row['root'] == scope['root'] == result['root'] == worker['root'] == registration['root']
             and row['split'] == registration['split'] and row['source'] == 'student'
             and row['engineering_checkpoint'] is False, 'ORIGINAL_STUDENT_SCOPE')
        if 'native_contract_sha256' in registration:
            need(hashes['NATIVE_CONTRACT.json']['sha256'] == registration['native_contract_sha256'], 'REGISTERED_NATIVE_CONTRACT')
        for key in ('model_sha256', 'stats_sha256', 'checkpoint_sha256'):
            need(row[key] == scope[key] == result[key] == final['student_delivery'][key], 'MODEL_IDENTITY')
        need(row['contract_sha256'] == hashes['NATIVE_CONTRACT.json']['sha256'], 'CONTRACT_BYTES')
        need(commit['trace_sha256'] == row['trace_sha256'] == hashes['native/trace.npz']['sha256']
             and commit['episode_sha256'] == hashes['native/episode.json']['sha256'], 'COMMITTED_BYTES')
        need(training['formal_optimizer_updates'] == final['actual_formal_updates'] == registration['formal_updates']
             and export['model'] == registration['model']
             and export['model_sha256'] == row['model_sha256']
             and training['provider']['checkpoint_sha256'] == row['checkpoint_sha256'], 'FORMAL_MODEL_SOURCE')
        need(audit['status'] == 'INDEPENDENT_STUDENT_ARRAY_AND_CALL_AUDIT_PASS', 'ORIGINAL_AUDIT')
        for key in ('root', 'accepted_controls', 'termination', 'full_success'):
            need(audit[key] == row[key], 'AUDIT_DISAGREEMENT')
        need(result['episode'] == row and result['worker'] == worker
             and final['student_delivery']['episode'] == row, 'DELIVERY_DISAGREEMENT')
        need(worker['optimizer_updates'] == audit['optimizer_updates'] == 0, 'NATIVE_NOT_TRAINING')
        outcome = 'SUCCESS' if row['full_success'] else 'POLICY_FAILURE'
        need(result['outcome'] == final['student_delivery']['outcome'] == outcome, 'OUTCOME_CHANGED')
    need(sha(archive) == proof['sha256'] and sha(acceptance) == expected_acceptance_sha,
         'SOURCE_CHANGED_DURING_READ')
    return dict(status='EXISTING_FORMAL_STUDENT_SOURCE_RECEIVED_NO_SCIENTIFIC_RECOMPUTE',
                archive=str(archive.resolve()), archive_sha256=proof['sha256'],
                acceptance=str(acceptance.resolve()), acceptance_sha256=expected_acceptance_sha,
                members=hashes, source_key=[row['checkpoint_sha256'], row['root'], row['trace_sha256']],
                episode=row, new_diagnostic_units=0, new_optimizer_updates=0, new_native_calls=0,
                consumed_root_no_replay=True, launchable=False)


def receive_registered(archive, acceptance, expected_acceptance_sha, registration_path,
                       registration_sha256):
    """Reusable current producer ABI with an externally frozen exact source binding.

    Different producer schemas fail closed; this does not invent a future ABI.
    The registration is a CPU intake binding, not a replacement scientific contract.
    """
    registration_path = Path(registration_path)
    need(sha(registration_path) == registration_sha256, 'REGISTRATION_BYTES')
    r = json.loads(registration_path.read_bytes())
    need(r.get('producer_abi') == 'B1_FORMAL_STUDENT_RESULT_ARCHIVE_V1', 'UNSUPPORTED_PRODUCER_ABI')
    need(type(r.get('root')) is int and r['split'] in ('development','confirmation'), 'REGISTERED_ROOT_SPLIT')
    m = r['model']
    need(m['dose'] in (30,120) and m['seed'] in (886101,886102,886103)
         and m['id'] == f"dose{m['dose']}_seed{m['seed']}" and r['formal_updates']==10000,
         'ORIGINAL_MODEL_RECIPE')
    need(len(r['native_contract_sha256'])==64
         and r['acceptance_sha256']==expected_acceptance_sha
         and r['archive_sha256']==sha(archive), 'SOURCE_BINDING')
    result = receive(archive,acceptance,expected_acceptance_sha,registration=r)
    result['registration_sha256']=registration_sha256
    result['registration_path']=str(registration_path.resolve())
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', required=True)
    p.add_argument('--acceptance', required=True)
    p.add_argument('--acceptance-sha256', required=True)
    p.add_argument('--registration')
    p.add_argument('--registration-sha256')
    a = p.parse_args()
    need(bool(a.registration)==bool(a.registration_sha256), 'REGISTRATION_AND_HASH_TOGETHER')
    result=(receive_registered(a.archive,a.acceptance,a.acceptance_sha256,a.registration,a.registration_sha256)
            if a.registration else receive(a.archive,a.acceptance,a.acceptance_sha256))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
