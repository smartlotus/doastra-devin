"""Collect four original oracle tables with the reviewed exact-Save byte reader."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import ModuleType

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
SOURCE = HERE.parent / 'rgb_context_fit_cpu/collect_predictions.py'


if __name__ == '__main__':
    # Reuse all source/privacy/version/size/hash checks unchanged. The only
    # reader change is the declared endpoint arm; runtime pointers are local.
    raw = SOURCE.read_bytes()
    text = raw.decode('utf-8')
    before, after = "for arm in ('BASE', 'RGB_CONTEXT')", "for arm in ('ORACLE_STATE',)"
    if text.count(before) != 1:
        raise ValueError('reviewed original prediction-reader arm inventory changed')
    module = ModuleType('privileged_prediction_reader')
    module.__file__ = str(SOURCE)
    exec(compile(text.replace(before, after), 'privileged-prediction-reader', 'exec'), module.__dict__)
    module.WORK = ROOT / '.runtime/ab_b_local_20261110/privileged_state_fit_cpu_001'
    module.TARGET = module.WORK / 'shard_01'
    binding = dict(original_reader=dict(bytes=len(raw), sha256=sha256(raw).hexdigest()),
                   modification='Single expected-arm inventory BASE/RGB_CONTEXT -> ORACLE_STATE; new runtime only.',
                   wrapper=dict(bytes=Path(__file__).stat().st_size, sha256=sha256(Path(__file__).read_bytes()).hexdigest()),
                   expected_tables=4, scientific_replay=False)
    path = module.WORK / 'PREDICTION_READER_BINDING_001.json'
    if path.exists():
        if json.loads(path.read_bytes()) != binding:
            raise ValueError('stored original-reader binding differs')
    else:
        with path.open('x', encoding='utf-8', newline='\n') as out:
            json.dump(binding, out, indent=2)
            out.write('\n')
    try:
        module.main()
    except Exception as error:
        print(json.dumps(dict(error_type=type(error).__name__, detail=str(error) if isinstance(error, ValueError) else None)))
        raise SystemExit(1)
