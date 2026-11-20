"""Real cold-unpack/readers and negative configuration tests; no model calls."""
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

from case_binding import ACT_CASE_SHA, ACT_OWNER, prepare, preflight, read, sha, write
from cloud_case import config_valid

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT/'reports/colab_maintenance_20261021/execution'
D = ROOT/'webhelp/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment'


def run():
    run = OUT/('validation_'+str(time.time_ns())); run.mkdir()
    original = ROOT/'plans/act_time_20261021/EXECUTION_CASE_001.json'
    case = read(original)
    bound = prepare(original, ACT_CASE_SHA, ACT_OWNER, run/'cold_package', run/'cold_assets', run/'bound', ROOT)
    production = preflight(case, sys.executable, bound['package_root'], bound['bound_spec'])
    if str(ROOT/'runs') in Path(bound['bound_spec']).read_text():
        raise ValueError('Old checkpoint root leaked into actual bound spec')
    # A short-lived placeholder permits validation only, never sent to Drive.
    access = run/'NO_REAL_ACCESS.json'
    write(access, dict(expires_at_epoch=time.time()+3600, access_token='OFFLINE_VALIDATION_NOT_A_CREDENTIAL'))
    refs = {k: dict(file_id='OFFLINE_NOT_PROVIDER', bytes=case[k]['bytes'], sha256=case[k]['sha256'])
            for k in ('package', 'environment')}
    refs.update({k:dict(file_id='OFFLINE_NOT_PROVIDER', bytes=v['bytes'], sha256=v['sha256'])
                 for k,v in case['external_assets'].items() if isinstance(v,dict)})
    transport = D/'drive_transport_20261021/drive_transport_models_v2.py'
    cfg = dict(case_path=str(original), case_sha256=ACT_CASE_SHA, owner_thread=ACT_OWNER,
        contract_path=str(ROOT/case['contract_path']), contract_sha256=case['contract_sha256'],
        namespace=str(D/'drive_transport_20261021/qualification/model_namespaces_v2/namespace-act_time.json'),
        transport_path=str(transport), transport_sha256=sha(transport), access_path=str(access),
        references=refs, endpoint='OFFLINE_NOT_A_VM', work=str(run/'never_created_cloud_work'))
    config_valid(cfg)
    module_spec = importlib.util.spec_from_file_location('real_namespace_contract', transport)
    tr = importlib.util.module_from_spec(module_spec); module_spec.loader.exec_module(tr)
    class ProviderBoundary:
        def metadata(self, folder):
            if folder != read(cfg['namespace'])['parent_id']:
                raise AssertionError('Wrong provider namespace reached')
            raise RuntimeError('INTENTIONAL_EXTERNAL_PROVIDER_BOUNDARY')
    try:
        tr.Store(ProviderBoundary(), private=run/'namespace_private').bind_namespace(read(cfg['namespace']), 'act_time')
    except RuntimeError as error:
        if str(error) != 'INTENTIONAL_EXTERNAL_PROVIDER_BOUNDARY': raise
    else: raise AssertionError('External boundary not reached')
    rejected = []
    for label, mutate in [
        ('wrong_owner', lambda x:x.update(owner_thread='ANOTHER_OWNER')),
        ('case_hash', lambda x:x.update(case_sha256='0'*64)),
        ('contract_hash', lambda x:x.update(contract_sha256='0'*64)),
        ('missing_contract', lambda x:x.update(contract_path=str(run/'ABSENT.json'))),
        ('package_hash', lambda x:x['references']['package'].update(sha256='0'*64)),
        ('checkpoint_hash', lambda x:x['references']['checkpoint'].update(sha256='0'*64)),
        ('missing_file_id', lambda x:x['references']['checkpoint'].update(file_id='')),
        ('transport_hash', lambda x:x.update(transport_sha256='0'*64)),
    ]:
        value = copy.deepcopy(cfg); mutate(value)
        try: config_valid(value)
        except (ValueError, FileNotFoundError): rejected.append(label)
        else: raise AssertionError('Unsafe config admitted: '+label)
    if Path(cfg['work']).exists():
        raise ValueError('Config validation created runtime work')
    receipt = dict(status='ACT_EXACT_COLD_PACKAGE_PRODUCTION_READER_PASS_MODEL_BOUNDARY',
        case_sha256=ACT_CASE_SHA, package_sha256=case['package']['sha256'], owner_thread=ACT_OWNER,
        production=production, negative_cases_rejected_before_API=rejected,
        real_asset_bytes_verified={k:v['bytes'] for k,v in case['external_assets'].items() if isinstance(v,dict)},
        actual_model_loads=0, actual_optimizer_updates=0, provider_calls=0, VM_calls=0,
        cloud_environment_installation='NOT_RUN_LOCAL_HOST_IS_NOT_CP313_CUDA',
        real_Store_namespace_manifest='DICT_VALIDATED_REACHED_METADATA_EXTERNAL_BOUNDARY',
        artifact_directory=str(run), observed_epoch=time.time())
    write(run/'VERIFICATION.json', receipt)
    print(json.dumps(receipt))


if __name__ == '__main__':run()
