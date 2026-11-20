"""Continuation payload for the existing remote.main lifecycle, Linux L4 only.

Stage this file, restore_original_inputs.py and packet.py outside the restored root.
The host launcher must execute this CLI instead of the original remote.py CLI.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import tarfile

from restore_original_inputs import load, restore


def extract_fresh(archive, destination):
    destination = Path(destination)
    destination.mkdir()  # never merge a previous partial restore
    with tarfile.open(archive) as source:
        source.extractall(destination, filter='data')


def restore_environment(root, remote, storage, native):
    """Original pinned offline recipe, with observations outside frozen members."""
    root = Path(root)
    area = root / 'continuation_environment'
    area.mkdir()
    bindings = remote.read(root / 'INPUT_BINDINGS.json')
    expected = remote.read(root / 'ENVIRONMENT.json')
    receipts = {}

    def fetch(key, name, seconds):
        path = area / name
        receipts[key] = remote.bounded(seconds, storage.fetch, bindings[key], path)
        return path

    remote.check(900)
    prior = remote.read(fetch('prior_environment_manifest', 'PARENT_ENVIRONMENT.json', 60))
    for key, parent_key in (('environment','base_archive'), ('source','source_archive'),
                            ('bootstrap','bootstrap'), ('supplements','supplements')):
        if any(bindings[key][k] != prior[parent_key][k] for k in ('file_id','bytes','sha256')):
            raise ValueError('Original environment chain differs: ' + key)
    base = fetch('environment', 'environment.tar', 600)
    frozen = area / 'wheelhouse'
    extract_fresh(base, frozen)
    if sys.version.split()[0] != expected['python'].split()[0]:
        raise RuntimeError('Exact original Python required')
    if remote.sha(frozen/'linux_requirements.lock') != prior['requirements']['sha256']:
        raise ValueError('Original environment lock differs')
    wheel = fetch('bootstrap', 'pip-25.2-py3-none-any.whl', 120)
    bootstrap = remote.read(root/'BOOTSTRAP.json')
    if wheel.stat().st_size != bootstrap['bytes'] or remote.sha(wheel) != bootstrap['sha256']:
        raise ValueError('Bootstrap identity differs')
    supplement_archive = fetch('supplements', 'prior_supplements.tar', 120)
    reused = area/'reused_supplements'
    extract_fresh(supplement_archive, reused)
    venv = root/'venv'
    if venv.exists():
        raise FileExistsError('Fresh continuation environment required')
    remote.execute([sys.executable,'-m','venv','--without-pip',venv], 'create_venv',60)
    py = venv/'bin/python'
    remote.execute([sys.executable,'-m','pip','--python',py,'install','--no-index','--no-deps',wheel], 'bootstrap_pip_offline',180)
    remote.execute([py,'-m','pip','install','--no-index','--require-hashes','--find-links',frozen/'wheels','-r',frozen/'linux_requirements.lock'], 'restore_environment',600)
    supplements = reused/'supplements'
    if supplements.exists():
        remote.execute([py,'-m','pip','install','--no-index','--no-deps',*sorted(supplements.glob('*.whl'))], 'install_pinned_supplements',180)
    remote.execute([py,'-m','pip','check'], 'pip_check',60)
    spec = remote.read(root/'NATIVE_OVERLAY_SPEC.json')
    binding = remote.read(root/'NATIVE_OVERLAY_BINDING.json')
    if any(binding[k] != spec[k] for k in ('bytes','sha256')):
        raise ValueError('Native overlay binding differs')
    overlay = area/'native_overlay.tar'
    receipts['native_overlay'] = remote.bounded(120, storage.fetch, binding, overlay)
    folder = area/'native_overlay'
    extract_fresh(overlay, folder)
    native.verify(folder, spec)
    if remote.sha(frozen/'linux_requirements.lock') != spec['base_lock_sha256']:
        raise ValueError('Native base lock differs')
    remote.execute([py,'-m','pip','install','--no-index','--no-deps','--require-hashes','--find-links',folder/'wheels','-r',folder/'requirements.lock'], 'install_native_overlay',180)
    remote.execute([py,'-m','pip','check'], 'native_pip_check',60)
    # A new observation, never ENVIRONMENT.json or another accepted packet member.
    code = ('import json,sys,importlib.metadata as m;from pathlib import Path;'
            'e=json.loads(Path("ENVIRONMENT.json").read_text());'
            'n=json.loads(Path("NATIVE_OVERLAY_SPEC.json").read_text());'
            'assert sys.version.split()[0]==e["python"].split()[0];'
            'assert all(m.version(k)==v for k,v in e["versions"].items());'
            'assert all(m.version(k)==v for k,v in n["versions"].items());'
            'Path("continuation_environment/OBSERVED.json").write_text(json.dumps('
            '{"versions":{k:m.version(k) for k in e["versions"]},"native_versions":n["versions"],"python":sys.version}))')
    remote.execute([py,'-c',code], 'native_metadata_only',60)
    remote.write(area/'RESTORE_RECEIPTS.json', receipts)
    remote.commit(storage, area/'OBSERVED.json', 'environment/continuation_observed')
    remote.commit(storage, area/'RESTORE_RECEIPTS.json', 'environment/continuation_restore_receipts')
    return py


def deploy_continuation(storage, root, remote, packet, entry, native, environment=restore_environment):
    """Replacement for deploy only; remote.main owns outcome and closeout."""
    root = Path(root)
    before = entry.preflight(root, runtime=False)
    if not before['pass']:
        raise ValueError('Continuation closure/owner check failed')
    remote.probe(storage)
    remote.check(480)
    source = remote.bounded(300, restore, root, packet, entry, lambda unused:storage)
    remote.write(root/'CONTINUATION_INPUT_RESTORE.json', source)
    remote.commit(storage, root/'CONTINUATION_INPUT_RESTORE.json', 'inputs/continuation_source_verified')
    py = environment(root, remote, storage, native)
    after = entry.preflight(root, runtime=False)
    if not after['pass'] or after['missing_input_count']:
        raise ValueError('Preparation changed accepted continuation')
    remote.execute([py, root/'resume_entry.py', '--runtime'], 'continuation_runtime_preflight',120)
    remote.check(900)
    # Original name retains original safe STOP grace and closeout log collection.
    remote.execute([py, root/'resume_entry.py', '--execute'], 'base0_train250_candidate250',
                   max(1, remote.read(root/'LEASE.json')['stop_new_work_at']-__import__('time').time()))
    result = remote.read(root/'runs/cloud/RESULT.json')
    state = remote.read(root/'runs/cloud/BUDGET.json')
    if result['status'] != 'COMPLETE' or result['step'] != 250 or state['used']['optimizer_updates'] != 250:
        raise RuntimeError('Original continuation incomplete; original closeout required')
    return dict(result, status='COMPLETE', task_id='SMOL_BASE250_001')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--packet-code', required=True, type=Path)
    args = parser.parse_args()
    if sys.platform != 'linux':
        raise RuntimeError('Original Linux L4 target required')
    root = args.root.resolve()
    packet_path = args.packet_code.resolve()
    sys.path.insert(0, str(root))
    os.chdir(root)
    packet = load('continuation_packet', packet_path)
    entry = load('continuation_entry', root/'resume_entry.py')
    checked = entry.preflight(root, runtime=False)
    if not checked['pass']:
        raise ValueError('Continuation closure/owner check failed before lifecycle')
    remote = load('continuation_original_remote', root/'remote.py')
    native = load('continuation_native', root/'native_overlay.py')
    remote.deploy = lambda storage: deploy_continuation(storage,root,remote,packet,entry,native)
    # Process-local substitution only; no original source, host owner or run006 edit.
    remote.main()


if __name__ == '__main__':
    main()
