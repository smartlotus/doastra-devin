"""Concrete offline MX resume packet. No credentials, provider or experiment IO.

012 lost its scientific boundary. The unchanged 013 controller consumes all 18
old prospective units and old residual caps; its diagnostic repair cannot make
those units replayable. Assemble real bindings, but fail closed on dispatch.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

from research.mx_kaggle_20261028.suffix013_diagnostics import build

ROOT = Path(__file__).resolve().parents[3]
REPORT = ROOT / 'reports/project_status_20261028/mx_resume019'
OLD = Path('.runtime/mx_suffix012_20261028')
ASSESSMENT = Path('reports/mx_kaggle_20261026/private_exchange001/launch010_evidence_gap001/ROOT_ASSESSMENT.json')


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def binding(root, name):
    path = root / name
    return dict(path=Path(name).as_posix(), sha256=digest(path), bytes=path.stat().st_size)


def derive_scope(assessment, terminal):
    accepted = assessment['completed_units']
    remaining = assessment['prospective_units']
    if len(accepted) != 6 or len(set(accepted)) != 6 or len(remaining) != 18 or len(set(remaining)) != 18 or set(accepted) & set(remaining):
        raise ValueError('Exact disjoint six accepted and eighteen outstanding units required')
    if terminal['status'] != 'FAILED_WRAPPER_REQUIRES_ROOT_RECONCILIATION' or terminal['terminal_provider_commit'] is not False:
        raise ValueError('012 terminal evidence changed; independent reassessment required')
    # No raw per-unit or native ledger survives in this exact terminal export.
    # Declarative new_optimizer_updates=0 and closure/quota are not measurements.
    possibly_exposed = set(remaining)
    return dict(accepted_units=accepted, outstanding_units=remaining,
                possibly_exposed012_units=remaining,
                safely_executable_units=[u for u in remaining if u not in possibly_exposed],
                requested_evaluations=18, allowed_new_optimizer_updates=0,
                accepted_count=6, accepted_outcomes=dict(success=4, failure=2),
                actual009_elapsed_s=None, actual012_exposure='UNKNOWN',
                original009_raw_ledger_restored=False, original012_raw_ledger_restored=False,
                inherited009_elapsed_upper_s=assessment['conservative_cumulative_eval_elapsed_upper_s'],
                unknown012_is_zero=False, automatic_replay=False)


def inspect(root=ROOT):
    root = Path(root)
    names = [ASSESSMENT, OLD/'frozen002/CONFIG.json', OLD/'frozen002/FROZEN.json',
             OLD/'frozen002/notebook.ipynb', OLD/'frozen002/lifecycle/SUBMISSION.json',
             OLD/'owner002/PREPARED.json', OLD/'owner002/REGISTRATION.json',
             OLD/'owner002/HOST_TEMPLATE.json', OLD/'observer001/TERMINAL.json',
             OLD/'error_outputs001/RESULT.json',
             OLD/'error_outputs001/files/MX_SUFFIX012_RESULT.json',
             OLD/'error_outputs001/files/MX_SUFFIX012_EVIDENCE.json']
    values = {str(n): read(root/n) for n in names if n.suffix == '.json'}
    get = lambda n: values[str(OLD/n)]
    cfg, frozen = get('frozen002/CONFIG.json'), get('frozen002/FROZEN.json')
    owner, submission = get('owner002/PREPARED.json'), get('frozen002/lifecycle/SUBMISSION.json')
    terminal = get('error_outputs001/files/MX_SUFFIX012_RESULT.json')
    outputs = get('error_outputs001/RESULT.json')
    if digest(root/OLD/'frozen002/CONFIG.json') != frozen['config_sha256'] or digest(root/OLD/'frozen002/notebook.ipynb') != frozen['notebook_sha256']:
        raise ValueError('012 frozen bytes differ')
    if submission != dict(kernel_id=141259627, version=1, ref='lotus30/mx-c0c1-eval18-20261028-012'):
        raise ValueError('Exact012 submission required')
    if owner['nonce'] != cfg['nonce'] or owner['kernel_ref'] != submission['ref'] or cfg['kernel_ref'] != submission['ref']:
        raise ValueError('012 owner/source identity mismatch')
    for filename, key in [('REGISTRATION.json', 'registration_sha256'), ('HOST_TEMPLATE.json', 'host_template_sha256')]:
        if digest(root/OLD/'owner002'/filename) != owner[key]:
            raise ValueError('012 owner binding drift')
    if owner['host_template_sha256'] != cfg['host_template_sha256']:
        raise ValueError('012 host config drift')
    for name, expected in cfg['source_input_receipt']['files'].items():
        path = root/OLD/'source002/upload'/name
        if path.stat().st_size != expected['bytes'] or digest(path) != expected['sha256']:
            raise ValueError('Actual012 submitted source drift: '+name)
    if terminal['evidence_sha256'] != digest(root/OLD/'error_outputs001/files/MX_SUFFIX012_EVIDENCE.json'):
        raise ValueError('Terminal evidence digest mismatch')
    if outputs['submission'] != submission or outputs['source_verified'] is not True or outputs['has_next_page'] is not False:
        raise ValueError('Exact terminal output index required')
    if {v['fileName'] for v in outputs['files']} != {'MX_SUFFIX012_RESULT.json','MX_SUFFIX012_EVIDENCE.json'}:
        raise ValueError('New output evidence exists; reassess before proceeding')
    observer = get('observer001/TERMINAL.json')
    if observer['submission'] != submission or observer['status'] != 'ERROR' or observer['source_verified'] is not True:
        raise ValueError('Exact source-verified ERROR observation required')
    assessment = values[str(ASSESSMENT)]
    with tarfile.open(root/OLD/'source002/upload/MX_SUFFIX010_PREPARATION.bin') as archive:
        packed = json.load(archive.extractfile('ROOT_ASSESSMENT.json'))
        index = json.load(archive.extractfile('PREPARATION_INDEX.json'))
    if packed != assessment or index['prospective_units'] != assessment['prospective_units'] or index['completed_units'] != assessment['completed_units']:
        raise ValueError('Actual submitted bundle unit scope differs')
    scope = derive_scope(assessment, terminal)
    return dict(status='BLOCKED_UNKNOWN012_NO_REPLAY', scope=scope,
                evidence=[binding(root, n) for n in names],
                old_submission=submission, old_owner_nonce=owner['nonce'],
                original_versioned_inputs=cfg['dataset_refs'][:5],
                source013={n: binding(root, p.relative_to(root)) for n,p in build.sources().items()},
                preserved_budget=dict(total_seconds=cfg['total_seconds'], supervisor_profile=cfg['supervisor_profile'],
                                      proposal_wall_seconds=cfg['proposal_wall_seconds'], phase_seconds=cfg['phase_seconds'],
                                      prior_native_residual=assessment['native_residual_derived'],
                                      prior_native_residual_is_currently_available=False),
                provider_calls=0, credentials_read=False, scientific_calls=0,
                required_next_evidence='Exact012 durable raw per-unit committed/opened ledger and native/elapsed charges, or independent proof bounding its execution before science; terminal ERROR, quota0 and missing outputs are insufficient.',
                root_support_compatibility='013 keeps012 profile ABI; old support can form a request but has no012 exposure reconciliation. Do not call prepare/export/freeze/submit until independent scope and cumulative budget reconciliation.')


def require_dispatchable(packet):
    if packet['status'] != 'READY' or len(packet['scope']['safely_executable_units']) != 18:
        raise RuntimeError('No admitted 18-unit continuation: UNKNOWN012 exposure; no owner export, freeze or submit')


def assemble(output):
    packet = inspect()
    output = Path(output).resolve()
    output.relative_to(REPORT)
    output.mkdir(parents=True, exist_ok=False)
    staged = build.stage_code(output/'source013', 'lotus30/mx-c0c1-diagnostics-source-20261028-013')
    packet['local_source_stage'] = staged
    packet['source_publication_authorized_by_this_packet'] = False
    with (output/'CONTINUATION.json').open('x', encoding='utf8') as stream:
        json.dump(packet, stream, indent=2)
    return packet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['inspect','assemble','check-dispatch'])
    parser.add_argument('--output')
    args = parser.parse_args()
    if args.command == 'assemble':
        if not args.output: parser.error('--output required')
        packet = assemble(args.output)
    else:
        packet = inspect()
    print(json.dumps(packet, indent=2))
    if args.command == 'check-dispatch':
        require_dispatchable(packet)


if __name__ == '__main__':
    main()
