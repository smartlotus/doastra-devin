"""Bind the existing ACT-TIME reader to verified final96 metadata, without cloud calls."""
import json
from pathlib import Path
from research.act_time_20261021.formal_inputs import EXPECTED, inspect
from research.act_time_20261021.formal_contract import file_sha

ROOT = Path(__file__).resolve().parents[2]


def stage(destination):
    destination = Path(destination).resolve()
    destination.relative_to(ROOT)
    run = ROOT/'reports/pusht_persistence_recovery_20261024/gpu001'
    acceptance = json.loads((run/'FINAL_ACCEPTANCE.json').read_bytes())
    if (acceptance['status'] != 'FOUR_FORMAL_MODELS_PROVIDER_VERIFIED'
            or acceptance['release']['status'] != 'RELEASE_CONFIRMED'):
        raise ValueError('Actual completed producer and release evidence required')
    sources = {}
    for relative in EXPECTED:
        source = ROOT/relative if relative in EXPECTED[:3] else run/'RETURNED/outputs'/relative
        if relative in EXPECTED[3:]:
            ref = acceptance['returned_files']['files']['outputs/'+relative]
            if source.stat().st_size != ref['bytes'] or file_sha(source) != ref['sha256']:
                raise ValueError('Actual independently returned producer metadata differs')
        sources[relative] = source
    destination.mkdir(parents=True, exist_ok=False)
    for relative, source in sources.items():
        target = destination/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as f:
            f.write(source.read_bytes())
    result = inspect(destination)
    if result['status'] != 'PRODUCER_METADATA_MATCHED_NOT_NATIVE_LAUNCH_ADMISSION':
        raise ValueError('Original ACT-TIME metadata reader did not accept actual inputs')
    result.update(producer_acceptance_sha256=file_sha(run/'FINAL_ACCEPTANCE.json'),
        cloud_calls=0, model_loads=0, optimizer_updates=0,
        remaining='Final TAR restoration and full receipt validation, frozen native environment and formal36 binding, qualification and admission')
    (destination/'METADATA_BOUND.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    return result


if __name__ == '__main__':
    import sys
    result = stage(sys.argv[1])
    print(json.dumps({k:result[k] for k in ('status','cloud_calls','model_loads','remaining')}))
