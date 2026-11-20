"""Separate immutable training provenance from prospective execution identity."""
from pathlib import Path
from research.pusht_formal_act_20261024.portable_unit.manifest import verify, read, sha, digest, inside


def verify_deployment(package, contract, model):
    package = Path(package).resolve()
    binding = contract['execution_deployment']
    if sha(package/'manifest.json') != binding['manifest_sha256']:
        raise ValueError('Execution manifest bytes differ')
    outer = verify(package)
    if outer['contract_id'] != binding['contract_id']:
        raise ValueError('Execution deployment identity differs')
    assets = {a['relative_path']: a for a in outer['assets']}
    data_path = outer['cubeplace_contract']
    if data_path not in assets:
        raise ValueError('Execution data contract is not a manifest asset')
    data = read(inside(package, data_path))
    if (data['contract_id'] != model['data_contract_id'] or
            data['contract_id'] != digest({k:v for k,v in data.items() if k!='contract_id'})):
        raise ValueError('Execution data identity differs from model training data')
    if (digest(data['stats']) != model['shared_stats_sha256'] or
            data['data']['fit_ids'] != model['base30_fit_ids'] or data['recipe'] != model['recipe']):
        raise ValueError('Execution normalization or recipe differs')
    source = package/'native_source'
    files = {}
    for p in sorted(source.rglob('*')):
        if not p.is_file() or '__pycache__' in p.parts:
            continue
        rel = p.relative_to(source).as_posix()
        asset_path = 'native_source/'+rel
        inside(package, asset_path)
        if asset_path not in assets:
            raise ValueError('Native source is not a manifest asset: '+rel)
        files[rel] = dict(bytes=p.stat().st_size, sha256=sha(p))
    if not files or files != contract['native_source_files']:
        raise ValueError('Execution native source closure differs')
    # No equality between training.outer_contract and this prospective outer.
    # verify_package separately enforces the model's original training identity.
    return outer
