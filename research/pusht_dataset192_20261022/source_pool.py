"""Bind the two real qualified sources without promoting the closed failed gate."""
from pathlib import Path
import shutil
from .admission import selection
from research.pusht_act_pool_20261021.portable_unit.manifest import read, sha, digest, atomic

ROOT = Path(__file__).resolve().parents[2]
SEMANTIC_FIELDS = ('task', 'source', 'scene', 'conditions', 'label', 'mujoco',
                   'numpy', 'render_backend', 'pixels', 'per_unit_sweeps',
                   'per_unit_live_cap', 'collection_per_unit_trial_controls')


def prepare(data, inputs, pool_id):
    data = Path(data)
    selected = selection(inputs['records'], inputs['audits'], inputs['admission_context'])
    if selected is None or selected != inputs['selection']:
        raise ValueError('Actual complete cohort selection is required')
    old_path = ROOT / '.runtime/pusht_round2_20261020_v1/bundle/ROUND2_CONTRACT.json'
    new_path = ROOT / 'plans/pusht_data_extension_20261022/EXECUTION_CONTRACT.json'
    old, new = read(old_path), read(new_path)
    if inputs['collection_contract_id'] != new['contract_id']:
        raise ValueError('Actual source contract differs')
    semantics = {key: old[key] for key in SEMANTIC_FIELDS}
    if any(new['native_config'][key] != value for key, value in semantics.items()):
        raise ValueError('Scientific producer semantics differ')
    production = {asset['path']: asset['sha256'] for asset in old['assets']}
    if any(new['production_assets'].get(key) != value for key, value in production.items()):
        raise ValueError('Original producer asset changed')
    semantic_sha = digest(dict(configuration=semantics, production_assets=production))
    old_result_path = ROOT / 'reports/pusht_round2_20261020_v1/QUALIFICATION_RESULT.json'
    old_audit_path = ROOT / 'reports/pusht_round2_20261020_v1/QUALIFICATION_RAW_AUDIT.json'
    old_env_path = ROOT / 'reports/pusht_round2_20261020_v1/NATIVE_ENVIRONMENT.json'
    new_result_path = ROOT / 'reports/pusht_data_extension_20261022/attempt001/SOURCE_QUALIFICATION.json'
    new_gate_path = ROOT / 'reports/pusht_data_extension_20261022/attempt001/ACTUAL_GATE_VERIFICATION.json'
    old_result, old_audit = read(old_result_path), read(old_audit_path)
    new_result, new_gate = read(new_result_path), read(new_gate_path)
    if (old_result['status'] != 'PASS_FULL_LINUX_PRODUCER_UNIT'
            or old_result['contract_id'] != old['contract_id']
            or old_audit['status'] != 'PASS_RAW_HASH_COUNTER_HOLD_REPLAY_RECOMPUTE'
            or old_audit['source_contract'] != old['contract_id']
            or old_audit['root'] != 2036102999 or old_audit['native_fields'] != 22
            or old_audit['label_qualified'] is not True):
        raise ValueError('Original source qualification not established')
    if (new_result['status'] != 'PASS_PRODUCTION_OBSERVATION_REPLAY_NOT_DATASET_ADMISSION'
            or new_result['contract_id'] != new['observation_contract']['contract_id']
            or new_result['error_type'] is not None or new_result['pending'] is not None
            or new_gate['status'] != 'ACTUAL_SAME_VM_T1_AND_WORLDA_PASS'
            or new_gate['contract_id'] != new['contract_id']
            or not all(new_gate['checks'].values())):
        raise ValueError('Actual new-VM production replay qualification not established')
    evidence = data / 'evidence'
    evidence.mkdir(parents=True, exist_ok=False)
    def retain(path, name):
        shutil.copyfile(path, evidence / name)
        return 'data/evidence/' + name
    shared = [retain(old_path, 'ORIGINAL_CONTRACT.json'), retain(new_path, 'EXTENSION_CONTRACT.json')]
    sources = []
    for name, cid, environment, paths in (
        ('old', old['contract_id'], sha(old_env_path),
         [(old_result_path, 'OLD_QUALIFICATION.json'), (old_audit_path, 'OLD_RAW_AUDIT.json'),
          (old_env_path, 'OLD_ENVIRONMENT.json')]),
        ('extension', new['contract_id'], new['environment_ref']['sha256'],
         [(new_result_path, 'NEW_WORLDA.json'), (new_gate_path, 'NEW_ACTUAL_GATE.json')]),
    ):
        binding = dict(semantic_contract_sha256=semantic_sha, environment_sha256=environment,
            production_assets_sha256=digest(production),
            observation_contract_sha256=new['observation_contract_sha256'])
        refs = shared + [retain(path, filename) for path, filename in paths]
        filename = name.upper() + '_SOURCE_BINDING.json'
        atomic(evidence / filename, dict(status='PASS', source_contract=cid, binding=binding,
            evidence_assets=refs, scope='Original producer plus actual cross-VM production observation replay',
            old_failed_static_gate_preserved=True, student_learning_claim=False))
        sources.append(dict(source_contract=cid, qualification_asset='data/evidence/' + filename, **binding))
    pool = dict(schema='pusht.explicit-source-pool.v1', status='ACCEPTED',
        pool_contract_id=pool_id, semantic_contract_sha256=semantic_sha, sources=sources,
        registered=192, retained_historical_unknowns=True, new_attempts=32)
    atomic(data / 'POOL_ADMISSION.json', pool)
    return pool
