"""Read-only formal36 recovery inventory; never loads a model or opens a unit.

The output is a preparation artifact, not a runtime state writer or launch ticket.
An environment CPU PASS cannot renew consumed qualification allowances.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.act_time_20261021.formal_contract import digest, units

EXPECTED_PYTHON = '3.13.16 (main, Oct  1 2026, 15:40:24) [GCC 13.3.0]'
CONTRACT_ID = '043fb300d4e55902c98d31fd52c82f931057f9757961917390d590eea0122866'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def evidence(path):
    path = Path(path).resolve()
    path.relative_to(ROOT)
    return dict(path=path.relative_to(ROOT).as_posix(), bytes=path.stat().st_size, sha256=sha(path))


def inspect_run(folder, contract):
    """Inspect without constructing Ledger (its constructor writes CONTRACT.json)."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    binding = folder / 'CONTRACT.json'
    if binding.exists() and read(binding) != contract:
        raise ValueError('Resume contract differs')
    events = folder / 'MODEL_EVENTS.jsonl'
    event_rows = [json.loads(x) for x in events.read_text().splitlines() if x.strip()] if events.exists() else []
    qopen, qresult = folder / 'qualification/OPEN.json', folder / 'qualification/RESULT.json'
    if qopen.exists() and read(qopen)['contract_sha256'] != digest(contract):
        raise ValueError('Qualification belongs to another contract')
    rows = []
    for unit in units(contract):
        directory = folder / 'episodes' / digest(unit['id'])
        opened, commit = directory / 'OPEN.json', directory / 'COMMIT.json'
        status = 'NOT_RUN'
        if opened.exists():
            value = read(opened)
            if value['unit'] != unit['id'] or value['contract_sha256'] != digest(contract):
                raise ValueError('Episode OPEN identity differs')
            status = 'UNKNOWN_OPEN_NO_REPLAY'
        if commit.exists():
            value = read(commit)
            if not opened.exists() or value['unit'] != unit['id'] or value['contract_sha256'] != digest(contract):
                raise ValueError('Commit identity differs')
            if value['outcome'] not in ('SUCCESS', 'FAILURE', 'INVALID_INITIAL'):
                raise ValueError('Invalid committed outcome')
            for name, expected in value['files'].items():
                if Path(name).name != name or sha(directory / name) != expected:
                    raise ValueError('Committed evidence differs')
            status = value['outcome']
        rows.append(dict(unit, status=status))
    return dict(path=folder.resolve().relative_to(ROOT).as_posix(),
                model_loads_entered=sum(r['kind'] == 'model_load_entered' for r in event_rows),
                strict_loads_returned=sum(r['kind'] == 'strict_model_load_returned' for r in event_rows),
                qualification_open=qopen.exists(), qualification_result=qresult.exists(),
                qualification_state='OPEN_NO_RESULT_NO_REPLAY' if qopen.exists() and not qresult.exists() else 'INSPECT_RESULT' if qresult.exists() else 'NOT_OPENED',
                files=[evidence(p) for p in (events, qopen, qresult, binding) if p.exists()], rows=rows)


def environment(path):
    if path is None:
        return dict(status='NO_NEW_ENVIRONMENT_EVIDENCE', scientific_admission=False)
    value = read(path)
    passed = (value.get('status') == 'CPU_INTERPRETER_STDLIB_PASS_NOT_SCIENTIFIC_ADMISSION'
              and value.get('identity', {}).get('python') == EXPECTED_PYTHON
              and all(value.get(k) == 0 for k in ('model_calls', 'native_simulation_calls', 'gpu_calls', 'qualification_calls')))
    return dict(evidence=evidence(path), status='EXACT_CPU_RUNTIME_PASS' if passed else 'ENVIRONMENT_NOT_ACCEPTED',
                scientific_admission=False, actual=value)


def prepare(contract_path, run_paths, runtime_evidence=None):
    contract = read(contract_path)
    if digest(contract) != CONTRACT_ID:
        raise ValueError('Not the original 032/035 frozen contract')
    qualification = ROOT / 'plans/act_time_20261021/FORMAL36_QUALIFICATION_DECISION_001.json'
    decision = read(qualification)
    runs = [inspect_run(p, contract) for p in run_paths]
    if len({r['path'] for r in runs}) != len(runs):
        raise ValueError('Duplicate historical run supplied')
    loads = sum(r['model_loads_entered'] for r in runs)
    blockers = ['OLD_QUALIFICATION_FAILURE_NO_RETRY_OR_REPLACEMENT',
                'NEW_BOOT_NATIVE_AND_PROVIDER_PERSISTENCE_NOT_ADMITTED']
    if loads >= decision['neural_calls']['model_loads']:
        blockers.append('ORIGINAL_MODEL_LOAD_ALLOWANCE_CONSUMED')
    if any(r['qualification_state'] == 'OPEN_NO_RESULT_NO_REPLAY' for r in runs):
        blockers.append('HISTORICAL_QUALIFICATION_UNKNOWN_PRESERVED')
    if any(row['status'] == 'UNKNOWN_OPEN_NO_REPLAY' for r in runs for row in r['rows']):
        blockers.append('FORMAL_OPEN_WITHOUT_COMMIT_STOP_ALL_SUCCESSORS')
    sealed_root = Path(contract_path).resolve().parent
    closure = [dict(evidence(sealed_root / name), frozen_expected=expected)
               for name, expected in contract['source_sha256'].items()]
    closure += [dict(evidence(ROOT / name), frozen_expected=None) for name in
                ('research/kaggle_adapter_20261024/act_time_local.py',
                 'research/act_eval_suffix_kaggle_20261026/cpu_runtime_probe.py')]
    for row in closure:
        if row['frozen_expected'] and row['sha256'] != row['frozen_expected']:
            blockers.append('FROZEN_SOURCE_DRIFT:' + row['path'])
    return dict(schema='act-time.kaggle.preparation.v1', status='PREPARED_BLOCKED_NO_LAUNCH',
                contract=evidence(contract_path), contract_identity=CONTRACT_ID,
                qualification_decision=evidence(qualification), scientific_scope=contract['scientific_scope'],
                historical_runs=runs, observed_model_loads=loads,
                original_model_load_allowance=decision['neural_calls']['model_loads'],
                qualification_failure_rule=decision['failure'], environment=environment(runtime_evidence),
                source_inventory=closure, blockers=blockers, can_launch=False,
                new_model_calls=0, new_native_calls=0, new_provider_calls=0,
                prospective_decision='Preserve 032/035 and closed036. Explicitly register a distinct finite new qualification identity and cumulative consumed cost, or close this route. This artifact does not authorize or execute either choice.',
                resume_rule='Use original exact contract and validated COMMIT hashes; any formal OPEN without COMMIT blocks the entire suffix. Never instantiate legacy run() as a resume.',
                persistence_gap='Legacy receipt has no file_id, but evaluator still requires file_id after tier substitution. Local SHA is not provider persistence; require real provider readback before any scientific commit.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--contract', type=Path, required=True)
    parser.add_argument('--run', type=Path, action='append', required=True)
    parser.add_argument('--runtime-evidence', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.contract, args.run, args.runtime_evidence)
    target = args.output.resolve()
    target.relative_to(ROOT / 'reports/act_time_kaggle_20261026')
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('x', encoding='utf8') as stream:
        json.dump(result, stream, indent=2); stream.write('\n')
    print(json.dumps(dict(status=result['status'], output=str(target), blockers=result['blockers'])))
