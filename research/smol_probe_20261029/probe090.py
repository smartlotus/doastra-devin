"""SmolVLA CONTRACT090 probe: import, metadata and declared-shape validation only.

This source implements operations O6-O8 of reports/project_status_20261029/
smol_contract090/CONTRACT090_DRAFT.json. It never constructs or loads a model,
never runs a forward, never calls a processor factory, and never falls back to a
preinstalled distribution: an import that resolves outside the admitted offline
overlay is a refusal. It has never been executed anywhere, so every property
claimed below is a property of this source, not an observation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import signal
import sys
import time
from importlib.metadata import version as distribution_version
from pathlib import Path

CONTRACT_PATH = (Path(__file__).resolve().parents[2]
                 / 'reports/project_status_20261029/smol_contract090/CONTRACT090_DRAFT.json')
# Pins, declared constants, stage caps and the wheel inventory are read from the
# contract at run time instead of duplicated here, so this source cannot drift
# from the document Root admits.
NETWORK_EVENTS = ('socket.connect', 'socket.sendto', 'socket.getaddrinfo',
                  'urllib.Request', 'http.client')
TRANSPORT_FILE_COUNT = 5
ADMITTED_CONTRACT_STATUS = 'DRAFT_NOT_FROZEN_NOT_ADMITTED_NOT_EXECUTED'


class Refuse(Exception):
    """A classified stop.

    code and message are positional-only so an observed payload key such as
    detail= or code= can never collide with them; with ordinary parameters that
    collision raises TypeError at the refusal site, which turns a classified
    failure into a crash on the admitted VM.
    """

    def __init__(self, code, message, /, **observed):
        super().__init__(code + ': ' + str(message))
        self.code, self.detail, self.observed = code, str(message), observed


def contract(path=CONTRACT_PATH):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def operation(document, step_id):
    return next(o for o in document['licensed_operations'] if o['id'] == step_id)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def dumps(value) -> str:
    """The contract's determinism rule: sorted keys, no timestamp dependence."""
    return json.dumps(value, indent=2, sort_keys=True) + '\n'


def write_once(path: Path, value) -> int:
    path = Path(path)
    if path.exists():
        raise Refuse('ARTIFACT_EXISTS', 'refusing to overwrite evidence: ' + str(path))
    path.write_text(dumps(value), encoding='utf-8')
    return path.stat().st_size


def overlay_digest(root: Path) -> str:
    """O5's exact algorithm: sorted [relpath, size, sha256], compact JSON, sha256."""
    root = Path(root)
    records = [[str(path.relative_to(root)).replace('\\', '/'), path.stat().st_size,
                sha(path)]
               for path in sorted(p for p in root.rglob('*') if p.is_file())]
    return hashlib.sha256(json.dumps(records, separators=(',', ':'))
                          .encode('utf-8')).hexdigest()


def install_network_guard(observations: list) -> None:
    """Make the zero-network claim capable of going red.

    A recorded audit event raises, so a phone-home during import fails the probe
    instead of passing silently. Without this the probe would only assert a
    literal zero that nothing observed.
    """
    def hook(event, args):
        if event in NETWORK_EVENTS:
            observations.append({'event': event,
                                 'args': [repr(a)[:200] for a in tuple(args)][:3]})
            raise Refuse('NETWORK_ATTEMPTED',
                         'network operation during a no-network probe',
                         event=event, index=len(observations) - 1)
    sys.addaudithook(hook)
    return hook


def arm_inner_alarm(seconds: int) -> None:
    if not hasattr(signal, 'SIGALRM'):
        raise Refuse('PLATFORM_UNSUPPORTED', 'SIGALRM is unavailable on this platform',
                     platform=sys.platform)
    def handler(signum, frame):
        raise Refuse('PROBE_INNER_ALARM', 'SIGALRM fired inside the probe',
                     inner_seconds=seconds)
    signal.signal(signal.SIGALRM, handler)
    signal.alarm(seconds)


def disarm_inner_alarm() -> None:
    if hasattr(signal, 'SIGALRM'):
        signal.alarm(0)


def peak_rss_bytes() -> int:
    """The contract's measurement; resource.getrusage is Unix-only."""
    try:
        import resource
    except ImportError as error:
        raise Refuse('PLATFORM_UNSUPPORTED', 'resource.getrusage is unavailable here',
                     error_type=type(error).__name__) from error
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def check_stage_cap(caps: dict, stage: str, started: float) -> None:
    elapsed = time.monotonic() - started
    if elapsed > caps[stage]:
        raise Refuse('STAGE_TIMEOUT', 'stage exceeded its cap: ' + stage,
                     cap_seconds=caps[stage], elapsed_seconds=round(elapsed, 3))


def require_stop_absent(stop_file) -> None:
    if stop_file is not None and Path(stop_file).exists():
        raise Refuse('STOP_PRESENT', 'STOP file observed before the next stage',
                     stop_file=str(stop_file))


def require_overlay(overlay: Path, name: str, module) -> str:
    """Prove the import came from the admitted overlay, never from site-packages."""
    path = getattr(module, '__file__', None) or ''
    resolved = str(Path(path).resolve())
    if not resolved.startswith(str(Path(overlay).resolve())):
        raise Refuse('IMPORT_OUTSIDE_OVERLAY',
                     '%s resolved outside the admitted overlay' % name,
                     resolved=resolved, overlay=str(overlay))
    return resolved


def check_version(name: str, module, expected: str) -> str:
    found = str(getattr(module, '__version__', 'ABSENT'))
    if found != expected:
        raise Refuse('VERSION_MISMATCH', 'version differs for ' + name,
                     found=found, expected=expected)
    return found


def check_receipt(receipt: dict, document: dict, contract_sha: str, source_sha: str) -> None:
    """O0's receipt is the only thing that makes this run admissible."""
    if receipt.get('authorized') is not True:
        raise Refuse('RECEIPT_UNAUTHORIZED', 'Root receipt does not authorise this probe',
                     keys=sorted(receipt))
    for field in ('contract_sha256', 'probe_source_sha256', 'interpreter_path',
                  'overlay_tree_digest', 'wall_seconds', 'expiry_epoch'):
        if field not in receipt:
            raise Refuse('RECEIPT_INCOMPLETE', 'receipt omits ' + field,
                         keys=sorted(receipt))
    if receipt['contract_sha256'] != contract_sha:
        raise Refuse('RECEIPT_BINDING', 'receipt binds a different contract',
                     receipt_contract_sha256=receipt['contract_sha256'],
                     observed=contract_sha)
    if receipt['probe_source_sha256'] != source_sha:
        raise Refuse('RECEIPT_PROBE_HASH', 'running source differs from the admitted probe',
                     observed=source_sha, receipt=receipt['probe_source_sha256'])
    caps = document['budget']['wall_clock']
    if receipt['wall_seconds'] != caps['probe_inner_alarm_seconds']:
        raise Refuse('RECEIPT_BUDGET', 'receipt wall_seconds differs from the contract',
                     receipt=receipt['wall_seconds'], contract=caps['probe_inner_alarm_seconds'])
    if receipt['expiry_epoch'] - time.time() > 600 or receipt['expiry_epoch'] <= time.time():
        raise Refuse('RECEIPT_EXPIRY', 'receipt is expired or outside the 600 s admission window',
                     expiry_epoch=receipt['expiry_epoch'], now_epoch=round(time.time(), 3))
    for counter in ('model_constructions', 'forwards', 'optimizer_updates'):
        if receipt.get(counter) != 0:
            raise Refuse('RECEIPT_COUNTER', 'receipt authorises a forbidden counter: ' + counter,
                         value=receipt[counter])
    if document['status'] != ADMITTED_CONTRACT_STATUS:
        raise Refuse('CONTRACT_STATUS', 'contract is not in the admitted draft status',
                     status=document['status'])


def read_transport(transport: Path, document: dict) -> dict:
    files = sorted(p for p in Path(transport).iterdir() if p.is_file())
    if len(files) != TRANSPORT_FILE_COUNT:
        raise Refuse('MOUNT_INVENTORY', 'expected the five frozen transport files',
                     found=[p.name for p in files])
    expected = {w['filename']: {'bytes': w['bytes'], 'sha256': w['sha256']}
                for w in document['frozen_inputs']['wheels']}
    expected['overlay.lock'] = {'bytes': document['frozen_inputs']['lock']['bytes'],
                                'sha256': document['frozen_inputs']['lock']['sha256']}
    observed = {p.name: {'bytes': p.stat().st_size, 'sha256': sha(p)} for p in files}
    for name, identity in observed.items():
        if name not in expected:
            raise Refuse('MOUNT_EXTRA_FILE', 'unexpected file in the transport mount', name=name)
        if identity != expected[name]:
            raise Refuse('MOUNT_HASH_MISMATCH', 'mounted file differs from the contract',
                         name=name, observed=identity, expected=expected[name])
    return observed


def run_probe(overlay: Path, output: Path, transport: Path, contract_path: Path,
              receipt_path: Path, stop_file=None) -> dict:
    """Body of O6 and O7 against an installed overlay. Returns the PROBE.json record."""
    document = contract(contract_path)
    pins = {w['name']: w['version'] for w in document['frozen_inputs']['wheels']}
    declared = operation(document, 'O7')['assertions']
    caps = document['budget']['wall_clock']['probe_stage_caps_seconds']
    started = time.monotonic()
    stage_start = {'imports': started}
    record = {'schema': 'doastra.smol.probe090.v1',
              'status': 'INTENT',
              'contract_sha256': sha(contract_path),
              'receipt_sha256': sha(receipt_path),
              'contract_status': document['status'],
              'model_constructions': 0, 'forwards': 0, 'backward_passes': 0,
              'optimizer_updates': 0, 'processor_factory_calls': 0,
              'native_steps': 0, 'episode_resets': 0, 'dataset_tensor_reads': 0,
              'device_tensor_allocations': 0, 'network_requests': 0,
              'download_bytes': 0, 'retries': 0,
              'network_observations': [], 'imports': {}, 'smokes': {},
              'declared': {}, 'config_surface': {}, 'refusal': None}
    install_network_guard(record['network_observations'])
    check_receipt(json.loads(Path(receipt_path).read_bytes()), document,
                  record['contract_sha256'], sha(Path(__file__)))

    require_stop_absent(stop_file)
    # tokenizers first: its native extension is the likeliest ABI failure, and
    # importing it alone keeps that failure attributable.
    for name in ('tokenizers', 'transformers', 'num2words', 'docopt'):
        try:
            module = __import__(name)
        except Exception as error:
            raise Refuse('IMPORT_FAILED', 'overlay module could not be imported: ' + name,
                         error_type=type(error).__name__,
                         error_message=str(error)[:200],
                         sys_path_head=[str(p) for p in sys.path[:5]]) from error
        record['imports'][name] = {'version': check_version(name, module, pins[name]),
                                   'path': require_overlay(overlay, name, module)}
    check_stage_cap(caps, 'imports', stage_start['imports'])
    stage_start['metadata_and_conflict_scan'] = time.monotonic()

    import docopt as docopt_module
    import num2words as num2words_module
    words = num2words_module.num2words(42)
    if words != 'forty-two':
        raise Refuse('SMOKE_NUM2WORDS', 'unexpected num2words result', value=words)
    parsed = docopt_module.docopt('Usage: demo [--flag] <name>', argv=['--flag', 'alice'])
    if parsed != {'--flag': True, '<name>': 'alice'}:
        raise Refuse('SMOKE_DOCOPT', 'unexpected docopt result', value=parsed)
    record['smokes'] = {'num2words_42': words, 'docopt': parsed}
    for name, pin in pins.items():
        found = distribution_version(name)
        if found != pin:
            raise Refuse('METADATA_VERSION_MISMATCH',
                         'distribution metadata differs for ' + name,
                         found=found, expected=pin)
        record['imports'][name]['metadata_version'] = found
    check_stage_cap(caps, 'metadata_and_conflict_scan',
                    stage_start['metadata_and_conflict_scan'])
    stage_start['config'] = time.monotonic()

    # O7 as written: import the symbols, build the config object on CPU, compare
    # the declared constants. The factory is checked as callable and deliberately
    # not called; an import failure is a refusal, never a skipped check.
    try:
        from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig as Alias
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAConfig
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from lerobot.policies.smolvla.modeling_smolvla import make_smolvla_pre_post_processors
    except Exception as error:
        raise Refuse('CONFIG_IMPORT_UNAVAILABLE',
                     'SmolVLA config surface could not be imported from the admitted tree',
                     error_type=type(error).__name__, error_message=str(error)[:200]) from error
    if SmolVLAConfig is not Alias:
        raise Refuse('CONFIG_IDENTITY', 'the two config imports name different objects')
    config = SmolVLAConfig(device='cpu')
    surface = {'config_imports_identical': True,
               'type': str(getattr(config, 'type', None)),
               'device': str(getattr(config, 'device', None)),
               'policy_callable': callable(SmolVLAPolicy),
               'processor_factory_callable': callable(make_smolvla_pre_post_processors),
               'processor_factory_called': False, 'policy_constructed': False}
    if surface['type'] != 'smolvla' or surface['device'] != 'cpu':
        raise Refuse('CONFIG_SURFACE', 'config type/device differ from the contract', **surface)
    if not surface['policy_callable'] or not surface['processor_factory_callable']:
        raise Refuse('CONFIG_SURFACE', 'expected callables are missing', **surface)
    record['config_surface'] = surface
    for key, expected in declared.items():
        found = getattr(config, key, 'ABSENT')
        found = found.tolist() if hasattr(found, 'tolist') else found
        if found != expected:
            raise Refuse('DECLARED_CONSTANT', 'declared value differs: ' + key,
                         found=found, expected=expected)
        record['declared'][key] = {'expected': expected, 'found': found, 'equal': True}
    record['parameter_shapes'] = operation(document, 'O7')['parameter_shapes']
    record['cuda'] = check_cuda(sys.modules.get('torch'))
    check_stage_cap(caps, 'config', stage_start['config'])
    stage_start['digests_and_output'] = time.monotonic()

    require_stop_absent(stop_file)
    record['transport'] = read_transport(transport, document)
    record['overlay_tree_digest'] = overlay_digest(overlay)
    record['peak_rss_bytes'] = peak_rss_bytes()
    ceiling = document['budget']['memory']['peak_rss_bytes_max']
    if record['peak_rss_bytes'] > ceiling:
        raise Refuse('PEAK_RSS_OVER', 'import footprint exceeded the contract ceiling',
                     peak_rss_bytes=record['peak_rss_bytes'], ceiling_bytes=ceiling)
    record['elapsed_seconds'] = round(time.monotonic() - started, 3)
    record['interpreter'] = {'executable': sys.executable,
                             'implementation': sys.implementation.name,
                             'version': sys.version.split()[0],
                             'isolated_flag': bool(getattr(sys.flags, 'isolated', False))}
    if record['network_observations']:
        raise Refuse('NETWORK_OBSERVED', 'network event recorded during the probe',
                     observed=len(record['network_observations']))
    record['status'] = 'PASS_VALIDATION_ONLY_NO_MODEL_NO_FORWARD'
    check_stage_cap(caps, 'digests_and_output', stage_start['digests_and_output'])
    return record


def check_cuda(torch_module):
    """CUDA must stay uninitialised AND invisible on this session."""
    if torch_module is None:
        raise Refuse('TORCH_ABSENT', 'torch was not imported with the config surface',
                     loaded_modules=len(sys.modules))
    cuda = torch_module.cuda
    state = {'available': bool(cuda.is_available()), 'initialized': bool(cuda.is_initialized())}
    if state['available'] or state['initialized']:
        raise Refuse('CUDA_OBSERVED', 'a CUDA device was reachable on a CPU-only probe', **state)
    return state


def seal(record: dict, output: Path, document=None) -> dict:
    """O8: write-once PROBE.json plus a hash chain over every input it bound."""
    document = document or contract()
    limits = document['budget']['disk']
    probe_bytes = write_once(output / 'PROBE.json', record)
    if probe_bytes > limits['probe_json_bytes_max']:
        raise Refuse('ARTIFACT_TOO_LARGE', 'PROBE.json exceeded its cap',
                     bytes=probe_bytes, cap_bytes=limits['probe_json_bytes_max'])
    binding = {'contract_sha256': record['contract_sha256'],
               'contract_status': record['contract_status'],
               'model_constructed': False, 'forward_executed': False,
               'optimizer_update_executed': False, 'network_access_executed': False,
               'overlay_tree_digest': record.get('overlay_tree_digest'),
               'probe_sha256': sha(output / 'PROBE.json'),
               'probe_size_bytes': probe_bytes,
               'probe_source_sha256': sha(Path(__file__)),
               'receipt_sha256': record['receipt_sha256'],
               # The probe never observes provider lifecycle; Root records this in
               # O9 (see ADMISSION_CHECKLIST.md item R6). False is not a claim.
               'provider_release_verified': False,
               'transport': record.get('transport', {}),
               # Measured before this file exists, so the number written into the
               # seal is the number the seal was checked against.
               'evidence_bytes_before_seal': sum(
                   p.stat().st_size for p in Path(output).iterdir()
                   if p.is_file() and p.name != 'PROBE_SHA256.json')}
    if binding['evidence_bytes_before_seal'] > limits['evidence_bytes_max']:
        raise Refuse('EVIDENCE_TOO_LARGE', 'evidence exceeded its cap',
                     bytes=binding['evidence_bytes_before_seal'],
                     cap_bytes=limits['evidence_bytes_max'])
    write_once(output / 'PROBE_SHA256.json', binding)
    return binding


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--overlay', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--transport', required=True, type=Path)
    parser.add_argument('--contract', required=True, type=Path)
    parser.add_argument('--receipt', required=True, type=Path)
    parser.add_argument('--stop', type=Path)
    args = parser.parse_args()
    try:
        inner = contract(args.contract)['budget']['wall_clock']['probe_inner_alarm_seconds']
        arm_inner_alarm(inner)
        record = run_probe(args.overlay, args.output, args.transport, args.contract,
                           args.receipt, args.stop)
        binding = seal(record, args.output)
        outcome, code = {'status': record['status'], 'seal': binding}, 0
    except Refuse as refusal:
        outcome, code = ({'status': 'REFUSED', 'code': refusal.code,
                          'detail': refusal.detail, 'observed': refusal.observed,
                          'model_constructions': 0, 'forwards': 0}), 2
        try:
            write_once(args.output / 'PROBE_REFUSED.json', outcome)
        except Refuse:
            pass
    finally:
        disarm_inner_alarm()
    print(dumps(outcome))
    return code


if __name__ == '__main__':
    raise SystemExit(main())
