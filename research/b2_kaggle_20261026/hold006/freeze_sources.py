"""Freeze this implementation and the fixed source inputs. Development only."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def main():
    plan_path = ROOT/'reports/b2_kaggle_20261026/hold005/PLAN.json'
    plan = json.loads(plan_path.read_text(encoding='utf-8-sig'))
    paths = [plan_path, ROOT/'research/b2_kaggle_20261026/predicate_core.py',
             ROOT/'reports/branch1_fresh_batch04_20261023/runtime/ORIGINAL_UNIT_CONTRACT.json']
    paths += list((HERE.parent/'hold005').glob('*.py'))
    paths += list(HERE.glob('*.py'))
    paths += [p for p in (HERE/'native_bundle').rglob('*') if p.is_file()]
    for item in plan['inputs']:
        trace = ROOT/Path(item['original_trace'].replace('\\', '/'))
        if hashlib.sha256(trace.read_bytes()).hexdigest() != item['original_trace_sha256']:
            raise ValueError('Source trace changed')
        contract = trace.parents[2]/'CONTRACT.json'
        if hashlib.sha256(contract.read_bytes()).hexdigest() != item['source_contract_sha256']:
            raise ValueError('Source contract changed')
        paths += [trace, contract]
    value = {'revision': 'HOLD006_EXECUTION_ONLY', 'original_plan_unchanged': True,
             'native_executed': False, 'files': {p.relative_to(ROOT).as_posix():
             hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(paths))}}
    with (HERE/'FREEZE.json').open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2)


if __name__ == '__main__':
    main()
