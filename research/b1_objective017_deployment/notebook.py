"""Generate a pinned Kaggle notebook without submitting it."""
import argparse
import hashlib
import json
from pathlib import Path

ENV_SHA = '008c68fb8cbf2ba08c103d5770bafb1138259768b409dcbe286d4e78fa192c0c'

BOOTSTRAP = "import hashlib, json, tarfile\nfrom pathlib import Path, PurePosixPath\ndef sha(path):\n    with path.open('rb') as stream:\n        return hashlib.file_digest(stream, 'sha256').hexdigest()\n\ndef unique(name, expected):\n    matches = [p for p in Path('/kaggle/input').rglob(name) if sha(p) == expected]\n    if len(matches) != 1:\n        raise ValueError('Missing/ambiguous pinned input: ' + name)\n    return matches[0]\n\n\nbinding_file = unique('PAIR_BINDING.json', BINDING_SHA)\nbinding = json.loads(binding_file.read_bytes())\nif binding['candidate_id'] != CANDIDATE_ID:\n    raise ValueError('Candidate differs')\nsource = binding_file.parent / 'pair_source.bin'\nif sha(source) != binding['source_sha256'] or source.stat().st_size != binding['source_bytes']:\n    raise ValueError('Source archive differs')\nseen = set()\nwith tarfile.open(source) as archive:\n    for member in archive:\n        name = member.name; rel = PurePosixPath(name)\n        if (not member.isfile() or name in seen or name not in binding['source_members']\n            or rel.is_absolute() or '..' in rel.parts or ':' in name or chr(92) in name):\n            raise ValueError('Unsafe source member')\n        raw = archive.extractfile(member).read()\n        if hashlib.sha256(raw).hexdigest() != binding['source_members'][name]:\n            raise ValueError('Source member differs')\n        dest = base / name; dest.parent.mkdir(parents=True, exist_ok=True)\n        dest.write_bytes(raw); seen.add(name)\nif seen != set(binding['source_members']):\n    raise ValueError('Source members missing')\ninputs = {}\nfor name, ref in binding['reuse_remote_assets'].items():\n    inputs[name] = unique(name, ref['sha256'])\n    if inputs[name].stat().st_size != ref['bytes']:\n        raise ValueError('Asset size differs')\ncontract = json.loads((base / 'PAIR_CONTRACT.json').read_bytes())\nspec = contract['runtime_requirements']\nenvironment = unique('manifest.json', ENV_SHA).parent\nwith (root / 'INPUTS_VERIFIED.json').open('x') as stream:\n    json.dump({'inputs': {k: str(v) for k,v in inputs.items()}, 'environment': str(environment), 'binding_sha256': BINDING_SHA, 'candidate_id': CANDIDATE_ID}, stream, indent=2)\n"

CODE = r'''
import time
started = time.monotonic()
import hashlib, json, os, signal, subprocess, sys, tarfile
from pathlib import Path, PurePosixPath
root = Path('/kaggle/working/b1_objective017'); root.mkdir(exist_ok=False)
base = Path('/kaggle/temp/b1_objective017'); base.mkdir(parents=True, exist_ok=False)

def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def unique(name, expected):
    matches = [p for p in Path('/kaggle/input').rglob(name) if sha(p) == expected]
    if len(matches) != 1:
        raise ValueError('Missing/ambiguous pinned input: ' + name)
    return matches[0]

def save(name, value):
    with (root / name).open('x') as stream:
        json.dump(value, stream, indent=2)

def bounded(argv, deadline, log_name, operation_seconds=None):
    if operation_seconds is not None:
        deadline = min(deadline, time.monotonic() + operation_seconds)
    remaining = deadline - time.monotonic()
    if remaining <= 30:
        raise TimeoutError('Insufficient stage time including shutdown grace')
    with (root / log_name).open('xb') as log:
        process = subprocess.Popen(argv, cwd=base, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            process.wait(timeout=remaining - 30)
        except subprocess.TimeoutExpired:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)
            try:
                process.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            raise TimeoutError('Stage exhausted; no replay')
    if process.returncode:
        raise RuntimeError('Stage failed: ' + str(process.returncode))

save('PROVIDER_CLOCK.json', {'started_monotonic': started, 'total_seconds': 2400,
     'setup_seconds': 900, 'child_seconds': 600, 'closeout_seconds': 900,
     'candidate_id': CANDIDATE_ID, 'automatic_replay': False})
env = dict(os.environ, PYTHONPATH=str(base), PYTHONDONTWRITEBYTECODE='1',
           HF_HUB_OFFLINE='1', PIP_NO_INDEX='1', CUDA_VISIBLE_DEVICES='0',
           CUBLAS_WORKSPACE_CONFIG=':4096:8')
runtime = base / 'runtime'
closeout_deadline = None
try:
    bootstrap_prefix = ('BINDING_SHA=' + repr(BINDING_SHA) + '\n'
        'CANDIDATE_ID=' + repr(CANDIDATE_ID) + '\nENV_SHA=' + repr(ENV_SHA) + '\n'
        'from pathlib import Path\nbase=Path(' + repr(str(base)) + ')\n'
        'root=Path(' + repr(str(root)) + ')\n')
    bounded([sys.executable, '-B', '-c', bootstrap_prefix + BOOTSTRAP],
            started+900, 'INPUTS.log')
    verified = json.loads((root/'INPUTS_VERIFIED.json').read_bytes())
    inputs = {k: Path(v) for k,v in verified['inputs'].items()}
    environment = Path(verified['environment'])
    setup_code = ('import json,sys; from pathlib import Path; '
        'from research.kaggle_adapter_20261024.environment import prepare; '
        'c=json.loads(Path(sys.argv[1]).read_bytes()); '
        'prepare(sys.argv[2],sys.argv[3],sys.argv[4],c["runtime_requirements"])')
    bounded([sys.executable, '-B', '-c', setup_code, str(base/'PAIR_CONTRACT.json'),
             str(environment), str(runtime), ENV_SHA], started+900, 'SETUP.log')
    python = runtime / 'venv/bin/python'
    dataset = base / 'training'
    stage_code = ('from research.b1_exposure_screen_20261025.staging import stage; '
                  'import sys; stage(sys.argv[1],sys.argv[2])')
    bounded([str(python), '-B', '-c', stage_code, str(inputs['training.bin']), str(dataset)],
            started+900, 'STAGING.log')
    if time.monotonic() >= started+900:
        raise TimeoutError('Setup exhausted before scientific child')
    sys.path.insert(0, str(base))
    from research.b1_exposure_screen_20261025.supervisor import supervise
    argv = [str(python), '-B', '-m', 'research.b1_objective_pair_20261028.entry',
        '--inputs', str(base/'inputs'), '--dataset', str(dataset),
        '--state', str(inputs['state.bin']), '--schedule', str(base/'SCHEDULE.json'),
        '--contract', str(base/'PAIR_CONTRACT.json'), '--output', str(root/'child/result'),
        '--provider-started-monotonic', str(started)]
    child = supervise(argv, root/'child', cwd=base, env=env, seconds=570, grace=30)
    closeout_deadline = min(started+2400, time.monotonic()+900)
    save('SUPERVISED_EXIT.json', child)
    save('CLOSEOUT_CLOCK.json', {'deadline_monotonic': closeout_deadline,
         'operation_guard_seconds': 300, 'host_readback_and_release_pending': True})
    archive_code = ('import json,sys; from pathlib import Path; '
        'from research.b1_exposure_screen_20261025.supervisor import archive_closed; '
        'p=Path(sys.argv[1]); r=archive_closed(p/"child",p/"RESULTS.tar"); '
        '(p/"ARCHIVE.json").write_text(json.dumps(r,indent=2))')
    bounded([str(python), '-B', '-c', archive_code, str(root)],
            closeout_deadline, 'ARCHIVE.log', operation_seconds=300)
    save('NOTEBOOK_TERMINAL.json', {'status': 'ARCHIVED_NOT_PROVIDER_ACCEPTED',
         'elapsed_seconds': time.monotonic()-started, 'child': child,
         'persistence_verified': False, 'release_verified': False})
except BaseException as error:
    save('NOTEBOOK_FAILURE.json', {'error_type': type(error).__name__,
         'elapsed_seconds': time.monotonic()-started, 'automatic_replay': False})
    raise
finally:
    # Preserve environment receipts even after failed setup; never persist the
    # multi-gigabyte venv as notebook output. This consumes the original clock.
    if closeout_deadline is None:
        closeout_deadline = min(started+2400, time.monotonic()+900)
    evidence_code = ('import json,sys,shutil,hashlib; from pathlib import Path; '
        'source=Path(sys.argv[1]); dest=Path(sys.argv[2]); dest.mkdir(); '
        'files=[p for p in source.iterdir() if p.is_file() and not p.is_symlink() '
        'and p.suffix in (".json",".log")] if source.exists() else []; '
        '[shutil.copyfile(p,dest/p.name) for p in files]; '
        'receipt={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in dest.iterdir()}; '
        '(dest/"INVENTORY.json").write_text(json.dumps(receipt,indent=2))')
    try:
        bounded([sys.executable, '-B', '-c', evidence_code, str(runtime),
                 str(root/'environment_evidence')], closeout_deadline,
                 'PRESERVE_ENVIRONMENT.log', operation_seconds=300)
    except BaseException as error:
        save('ENVIRONMENT_EVIDENCE_FAILURE.json', {'error_type': type(error).__name__,
             'elapsed_seconds': time.monotonic()-started, 'acceptance_allowed': False})
        raise
'''


def build(packet, destination):
    packet = Path(packet)
    raw = (packet / 'PAIR_BINDING.json').read_bytes()
    binding = json.loads(raw)
    prefix = ('BINDING_SHA=' + repr(hashlib.sha256(raw).hexdigest()) + '\n'
              'CANDIDATE_ID=' + repr(binding['candidate_id']) + '\n'
              'ENV_SHA=' + repr(ENV_SHA) + '\n'
              'BOOTSTRAP=' + repr(BOOTSTRAP) + '\n')
    source = prefix + CODE
    compile(source, 'objective017-notebook', 'exec')
    # Kaggle executes notebooks through papermill, which aborts with
    # "No kernel name found in notebook" unless metadata carries a kernelspec,
    # and nbformat minor 5 requires a stable cell id.
    notebook = {'nbformat': 4, 'nbformat_minor': 5, 'metadata': {
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python'}},
        'cells': [
        {'cell_type': 'code', 'id': 'objective017-cell-00',
         'execution_count': None, 'metadata': {}, 'outputs': [],
         'source': source.splitlines(keepends=True)}]}
    with Path(destination).open('x', encoding='utf-8') as stream:
        json.dump(notebook, stream, indent=1)
    return source


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--packet', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    build(args.packet, args.output)
