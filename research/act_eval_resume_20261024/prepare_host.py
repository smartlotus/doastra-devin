"""Prepare a new explicit continuation binding locally, without issuing admission."""
from pathlib import Path
import argparse
import json
from research.act_eval_suffix_20261024.host import validate, ROOT
from research.pusht_formal_eval_20261024.ledger import read, durable_new, file_sha


def prepare(destination, packet, plan_path):
    destination, packet, plan_path = (Path(p).resolve() for p in (destination, packet, plan_path))
    for p in (destination, packet, plan_path): p.relative_to(ROOT)
    if destination.exists(): raise FileExistsError('New preparation directory required')
    parent = ROOT / 'reports/pusht_formal_eval_20261024/suffix001/HOST_BINDING.json'
    b = read(parent)
    plan = read(plan_path)
    continuation = plan['successor_manifest']
    destination.mkdir(parents=True)
    durable_new(destination / 'CONTINUATION.json', continuation)
    b.update(alias='act-eval376-' + destination.name,
             run_dir=str(destination / 'run'), private_dir=str(ROOT / '.runtime/act_eval_resume_20261024' / destination.name))
    private = Path(b['private_dir'])
    if private.exists(): raise FileExistsError('Private runtime identity already used')
    b.update(access_path=str(private / 'access_current.json'),
             initial_access_generation=str(private / 'access_initial.json'),
             access_projection=str(private / 'access_initial.json'))
    for key, path in (('source_packet', packet / 'SOURCE_PACKET.tar'),
                      ('prepared_packet', packet / 'SUFFIX_PREPARED.json'),
                      ('continuation', destination / 'CONTINUATION.json'), ('resume_plan', plan_path)):
        b[key + '_path'] = path.relative_to(ROOT).as_posix()
        b[key + '_sha256'] = file_sha(path)
    sources = set(b['source_sha256']) | {
        'research/pusht_host_repair_20261024/kernel_reconnect.py',
        'research/act_eval_resume_20261024/restore.py',
        'research/act_eval_resume_20261024/preload.py'}
    b['source_sha256'] = {name: file_sha(ROOT / name) for name in sorted(sources)}
    binding = destination / 'HOST_BINDING_DRAFT.json'
    durable_new(binding, b)
    validate(binding, require_access=False)
    report = dict(status='LOCAL_CONTINUATION_HOST_VALIDATED_NOT_ADMITTED',
                  host_binding_sha256=file_sha(binding), parent_binding_sha256=file_sha(parent),
                  source_packet_sha256=b['source_packet_sha256'], resume_plan_sha256=file_sha(plan_path),
                  original_denominator=384, remaining_episodes=plan['expected_counts']['NOT_RUN'],
                  preserved_completed=len(plan['completed_units']), historical_unknown=1,
                  actual_new_model_calls=0, cloud_calls=0, credential_exported=False,
                  admission_issued=False, run_created=False,
                  pending=['Fresh resource availability and access', 'New authorized admission',
                           'Live original-kernel reconnect and same-VM qualification'])
    durable_new(destination / 'PREPARATION.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('destination', 'packet', 'plan'): parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.destination, args.packet, args.plan)))
