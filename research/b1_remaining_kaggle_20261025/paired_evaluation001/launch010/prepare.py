"""Build public local inventory or an unsubmitted CPU refusal notebook.

Neither subcommand accesses credentials, calls a provider, installs an
environment or starts a job. Endpoint identities must be supplied by root.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

from ..job_prepare004.entry_block import immutable, read, sha
from ..native_matrix001.evaluation_job import validate_job
from ..provider_persistence010.entry import source_bindings, verify_sources
from ..successor_scope010.scope import reconcile_009, REMAINING_KEYS
from research.b1_formal30_20261024.runtime import verify_integration_sources
from research.pusht_formal_act_20261024.portable_unit.manifest import verify
from .run_vm import budget_evidence


def inventory(deployment, parent_job, registration, terminal, destination, *, expected_manifest_sha256):
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError('Absent public inventory required')
    deployment = Path(deployment).resolve()
    if sha(deployment / 'manifest.json') != expected_manifest_sha256:
        raise ValueError('Prospective manifest differs')
    outer = verify(deployment)
    if outer.get('fixture_only') is not False or not outer.get('evaluation_provenance', {}).get('provider_persistence010'):
        raise ValueError('Actual provider010 source overlay required')
    sources = source_bindings()
    verify_sources(deployment, outer, sources)
    verify_integration_sources(deployment, outer)
    job, reg = read(parent_job), read(registration)
    validate_job(job, reg)
    exposure = reconcile_009(terminal)
    if exposure['parent_job_id'] != job['job_id']:
        raise ValueError('Attempt009 belongs to another job')
    record = dict(status='PUBLIC_PREPARATION_INVENTORY_NOT_VM_OR_JOB_FREEZE',
        execution_deployment=dict(contract_id=outer['contract_id'], manifest_sha256=expected_manifest_sha256),
        local_deployment=str(deployment), production_sources=sources,
        parent_job_sha256=sha(parent_job), registration_sha256=sha(registration),
        parent_job_id=job['job_id'], retained_exposure=exposure,
        remaining_case_keys=list(REMAINING_KEYS), budget=budget_evidence(),
        missing_actual_vm_bindings=['prepared LinuxCPython3.13 interpreter path and full-byteSHA256',
            'actual assigned endpoint and public exchange configurationSHA256',
            'actual VM paths to verified deployment, six models, teacher and historical inputs',
            'VM environment/source pins and unchanged2GiB runtime output floor',
            'root-selected cumulative cost evidence identity'],
        provider_calls=0, model_queries=0, credential_read=False,
        job_frozen=False, vm_prepared=False, job_started=False, execution_admissible=False)
    destination.parent.mkdir(parents=True, exist_ok=True)
    immutable(destination, record)
    return record


def notebook(destination, *, endpoint, inventory_path, kernel_seconds=2400):
    """An explicit refusal artifact, private CPU metadata, never submitted."""
    if not re.fullmatch(r'[a-z0-9][a-z0-9_-]*/[a-z0-9][a-z0-9-]{2,99}', endpoint):
        raise ValueError('Actual root-assigned Kaggle owner/slug required')
    budget_evidence(kernel_seconds=kernel_seconds)
    packet = read(inventory_path)
    if packet.get('status') != 'PUBLIC_PREPARATION_INVENTORY_NOT_VM_OR_JOB_FREEZE':
        raise ValueError('Actual public preparation inventory required')
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError('Absent notebook preparation directory required')
    wrapper = Path(__file__).with_name('run_vm.py')
    source = wrapper.read_text(encoding='utf8')
    command = ['b1_launch010_refusal.py', '--kernel-seconds', str(kernel_seconds),
               '--inventory-sha256', sha(inventory_path),
               '--result', '/kaggle/working/B1_LAUNCH010_REFUSAL.json']
    cell = ('from pathlib import Path\nimport runpy, sys\n'
        "wrapper = Path('/kaggle/working/b1_launch010_refusal.py')\n"
        'with wrapper.open("x", encoding="utf8") as stream:\n'
        '    stream.write(' + repr(source) + ')\n'
        'sys.argv = ' + repr(command) + '\n'
        'runpy.run_path(str(wrapper), run_name="__main__")\n')
    content = dict(cells=[dict(cell_type='code', execution_count=None, metadata={}, outputs=[], source=cell)],
                   metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3')),
                   nbformat=4, nbformat_minor=5)
    metadata = dict(id=endpoint, title=endpoint.split('/')[1], code_file='refusal.ipynb',
        language='python', kernel_type='notebook', is_private=True, enable_gpu=False,
        enable_internet=False, dataset_sources=[], competition_sources=[], kernel_sources=[])
    destination.mkdir(parents=True, exist_ok=False)
    immutable(destination / 'refusal.ipynb', content)
    immutable(destination / 'kernel-metadata.json', metadata)
    receipt = dict(status='PRIVATE_CPU_REFUSAL_NOTEBOOK_PREPARED_NOT_SUBMITTED', endpoint=endpoint,
        wrapper_sha256=hashlib.sha256(source.encode('utf8')).hexdigest(),
        inventory_sha256=sha(inventory_path), kernel_seconds=kernel_seconds,
        submitted=False, gpu_requested=False, provider_calls=0, credential_read=False,
        execution_admissible=False)
    immutable(destination / 'PREPARE_RECEIPT.json', receipt)
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    public = commands.add_parser('inventory')
    for name in ('deployment', 'parent-job', 'registration', 'terminal', 'destination', 'manifest-sha256'):
        public.add_argument('--' + name, required=True)
    preview = commands.add_parser('notebook')
    for name in ('destination', 'endpoint', 'inventory'):
        preview.add_argument('--' + name, required=True)
    args = parser.parse_args()
    if args.command == 'inventory':
        result = inventory(args.deployment, args.parent_job, args.registration, args.terminal,
                           args.destination, expected_manifest_sha256=args.manifest_sha256)
    else:
        result = notebook(args.destination, endpoint=args.endpoint, inventory_path=args.inventory)
    print(json.dumps(result, sort_keys=True))
