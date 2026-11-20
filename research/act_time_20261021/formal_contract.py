"""Read the separate 36-episode contract without importing a model or simulator."""
import hashlib
import json
from pathlib import Path

ARMS = {'ACT_H6': [16, 6, None], 'ACT_H1': [16, 1, None], 'ACT_TE': [16, 1, .01]}
CONDITIONS = ['home', 'target_x_p030']
REQUIRED = ('reservation', 'dataset_admission', 'model_manifest', 'checkpoint',
            'config', 'backbone', 'statistics', 'native_package', 'qualification_plan',
            'scope_decision','data_manifest','selection','training_run','training_terminal',
            'final_receipt','model_provider_ref')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()


def read(path):
    def invalid(value):raise ValueError('Nonfinite JSON value: '+value)
    return json.loads(Path(path).read_text(encoding='utf8'),parse_constant=invalid)


def units(contract):
    return [dict(id=f'{root}:{condition}:{arm}', root=root, condition=condition, arm=arm)
            for root in contract['development_roots'] for condition in CONDITIONS for arm in ARMS]


def validate(contract, root, *, require_bound=True):
    if any(contract.get(k) != v for k,v in contract['scientific_scope'].items()):
        raise ValueError('Approved scientific scope and executable fields differ')
    if (contract['schema'] != 'act-time.formal36.v1' or contract['arms'] != ARMS
            or contract['conditions'] != CONDITIONS or contract['episodes'] != 36
            or contract['optimizer_updates'] != 0 or contract['seed'] != 7101
            or contract['dose'] != 96 or contract['checkpoint_selection'] != 'fixed_final'
            or contract['confirmation_pool'] != 'EXCLUDED'):
        raise ValueError('Formal scientific scope differs')
    roots = contract['development_roots']
    if len(roots) != 6 or any(type(x) is not int for x in roots) or len(set(roots)) != 6:
        raise ValueError('Exactly six distinct development roots required')
    if contract['unit_order'] != units(contract): raise ValueError('Frozen 36-unit order differs')
    if contract['max_controls'] != 1000 or contract['final_step'] != 5000:
        raise ValueError('Original control/final model limits differ')
    if contract['success'] != {'distance_m': .015, 'yaw_deg': 5, 'mode': 'first_simultaneous'}:
        raise ValueError('Original evaluation predicate differs')
    missing = []
    for key in REQUIRED:
        asset = contract['bindings'].get(key)
        if not asset or asset.get('status') == 'UNBOUND':
            missing.append(key); continue
        if asset.get('status') != 'BOUND': raise ValueError('Invalid binding status: ' + key)
        relative = Path(asset['path'])
        if relative.is_absolute() or '..' in relative.parts: raise ValueError('Portable relative binding required')
        path = (Path(root) / relative).resolve(); path.relative_to(Path(root).resolve())
        if file_sha(path) != asset['sha256']: raise ValueError('Binding bytes differ: ' + key)
        if key == 'reservation':
            reservation = read(path)['reservation']
            if (reservation['status'] != 'RESERVED_WITH_DISCLOSED_COVERAGE'
                    or reservation['owner_thread'] != contract['owner_thread']
                    or reservation['roles']['development'] != roots):
                raise ValueError('Actual root reservation differs')
        if key == 'scope_decision' and read(path).get('approved_scientific_scope_sha256') != digest(contract['scientific_scope']):
            raise ValueError('Scope decision does not bind this proposal')
        if key == 'qualification_plan':
            q=read(path)
            if q.get('status')!='R0_ADOPTED_IN_SCOPE_PREFIX_NOT_EXECUTED' or q.get('fixture_root')!=2036102999:
                raise ValueError('Approved qualification prefix missing')
    if require_bound and missing: raise ValueError('UNBOUND: ' + ', '.join(missing))
    if require_bound:
        for name, sha in contract['source_sha256'].items():
            path=(Path(root)/name).resolve();path.relative_to(Path(root).resolve())
            if file_sha(path)!=sha:raise ValueError('Executing source differs: '+name)
    return missing


def validate_model_manifest(manifest, contract, root):
    """Reject engineering or best-checkpoint substitutions before model construction."""
    expected = dict(schema='doastra.pusht.act-final.v1',status='FINAL_5000_PROVIDER_VERIFIED',
                    model_id='96_7101',seed=7101,dose=96)
    if any(manifest.get(k) != v for k, v in expected.items()):
        raise ValueError('Formal large96 final model required')
    if type(manifest.get('step')) is not int or manifest['step'] != contract['final_step']:
        raise ValueError('Final training step differs')
    for key in ('checkpoint', 'config','data_manifest','selection'):
        if manifest.get(key + '_sha256') != contract['bindings'][key]['sha256']:
            raise ValueError('Formal model provenance differs: ' + key)
    from research.pusht_act_pool_20261021.portable_unit.manifest import digest as portable_digest
    bindings=contract['bindings']
    def path(key):return Path(root)/bindings[key]['path']
    stats=read(path('statistics'));stats=stats.get('stats',stats)
    if portable_digest(stats)!=manifest['normalization_sha256']:
        raise ValueError('Actual model normalization differs')
    identity=portable_digest({k:manifest[k] for k in
        ('training_contract_id','data_manifest_sha256','model_id','seed','dose','platform')})
    if manifest['identity']!=identity:raise ValueError('Training identity digest differs')
    for key in ('training_run','training_terminal','final_receipt'):
        value=read(path(key))
        if value['identity']!=identity:raise ValueError('Original training receipt identity differs')
        if key!='training_run' and value['step']!=5000:raise ValueError('Original final step differs')
        if key!='final_receipt' and value['training_contract_id']!=manifest['training_contract_id']:
            raise ValueError('Training contract differs')
    final=read(path('final_receipt'))
    if (final.get('schema')!='doastra.round2.checkpoint.v1' or final.get('status')!='COMMITTED'
            or final['sha256']!=manifest['checkpoint_sha256'] or final['bytes']!=manifest['checkpoint_bytes']
            or file_sha(path('final_receipt'))!=manifest['final_receipt_sha256']):
        raise ValueError('Original final capsule receipt differs')
    if read(path('training_terminal')).get('status')!='COMPLETE_FIXED_FINAL':
        raise ValueError('Training not complete at fixed final')
    if file_sha(path('model_provider_ref'))!=manifest['provider_ref_sha256']:
        raise ValueError('Model provider receipt identity differs')

