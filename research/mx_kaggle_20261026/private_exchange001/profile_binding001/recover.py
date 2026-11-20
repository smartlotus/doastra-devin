"""Recover public MX measurements only; no credentials, providers or model imports."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
BASE = 'reports/act_time_mix_20261021/kernelv3_verified_evidence/'
PACKET = 'reports/mx_kaggle_20261026/private_exchange001/packet010/cold/'
MANIFEST = '7f5c403dd1ab9d83b4554faf284338bcdc72315e6608618f43cbda2d9883dab8'


def recover():
    refs = {}
    def read(name):
        raw = (ROOT/name).read_bytes()
        refs[name] = {'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw)}
        return json.loads(raw)
    contract = read(PACKET+'MX_CONTRACT.json')
    manifest = read(PACKET+'MX_EXECUTION_PACKET.json')
    assert refs[PACKET+'MX_EXECUTION_PACKET.json']['sha256'] == MANIFEST
    assert contract['total_updates'] == 500 and contract['expected_episodes'] == 24
    cp = [read(BASE+'run/job/'+arm+'-STEP2_PROVIDER.json') for arm in ('C0','C1')]
    theta = read(BASE+'run/job/THETA0_PROVIDER.json')
    get = read(BASE+'host/POST_RELEASE_READBACK_001.json')
    old = read(BASE+'host/REMOTE_FINAL.json')
    for receipt in cp+[theta,get['artifact']]:
        assert receipt['tier'] == 'PROVIDER_API_FULL_BYTE_SHA256_READBACK'
        assert receipt['line'] == 'mx01'
    assert get['status'] == 'POST_RELEASE_FULL_SHA256_PASS'
    assert old['cloud_result']['actual_counters']['optimizer_returned'] == 8
    settings = read('research/mx_kaggle_20261026/private_exchange001/SETTINGS_TEMPLATE.json')
    settings['overlay_manifest_sha256'] = MANIFEST
    settings['note'] = 'PARTIALLY_BOUND: exact packet010 identity only; no recovered Kaggle runtime/storage measurement; NOT LAUNCHABLE'
    for name in ('reports/act_time_mix_20261021/FORMAL_V1_HANDOFF.md',
                 'reports/mx_formal_archive_20261024/ACTUAL_INPUTS_001.json',
                 'research/act_time_mix_20261021/formal_v1/train.py',
                 'research/act_time_mix_20261021/formal_v1/native.py',
                 'research/act_time_mix_20261021/formal_v1/access_worker.py',
                 'research/mx_kaggle_20261025/cloud_prepare.py',
                 'research/mx_kaggle_20261026/private_exchange001/entry.py'):
        raw=(ROOT/name).read_bytes()
        refs[name]={'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)}
    measured = dict(provider='Colab T4 engineering R4, NOT Kaggle formal',
        checkpoint_bytes=[p['bytes'] for p in cp], theta0_bytes=theta['bytes'],
        final_archive_bytes=get['bytes'],
        windows_drive_get_seconds=get['completed_epoch']-get['started_epoch'],
        formal_updates=0, native_rollouts=0, actual_engineering_optimizer_returns=8)
    derived = dict(status='ILLUSTRATIVE_CAPACITY_ESTIMATE_NOT_BOUND_OR_MEASUREMENT',
        retained_checkpoint_count=20,
        checkpoint_payload_if_old_size_repeats=20*max(p['bytes'] for p in cp),
        run_plus_uncompressed_final_archive_if_old_size_repeats=40*max(p['bytes'] for p in cp),
        excludes='prefix, trajectories, logs, metadata, archive padding, temporary serialization, inputs, environment, safety margin',
        formal_input_checkpoint_bytes=contract['initial_model']['checkpoint']['bytes'],
        formal_input_checkpoint_is_not_MX_output_capsule=True)
    fields = {}
    def leaves(value, prefix=''):
        for key, item in value.items():
            name = prefix+key
            if isinstance(item,dict): yield from leaves(item,name+'.')
            else: yield name,item
    for name,value in leaves(settings):
        if name == 'note': continue
        if name == 'overlay_manifest_sha256': kind='EXACT_SOURCE_IDENTITY_BOUND'
        elif name == 'preparation_seconds': kind='EXISTING_CONTROLLER_CAP_NOT_MEASURED'
        elif value is not None: kind='TEMPLATE_PATH_CHOICE_NOT_OBSERVED'
        elif name.startswith('job_profile.') or name in ('wall_seconds','publication_seconds','stop_grace_seconds'):
            kind='UNBOUND_NO_APPLICABLE_KAGGLE_MEASUREMENT'
        else: kind='ROOT_EXECUTION_BINDING_REQUIRED'
        fields[name]={'value':value,'classification':kind}
    return settings,dict(status='EVIDENCE_RECOVERED_NOT_SCIENCE_ADMITTED',
        scientific_scope={'updates':500,'episodes':24,'seed':7101},
        measured_historical=measured,derived_estimates=derived,settings_fields=fields,
        evidence=refs,provider_calls=0,credential_body_reads=0,model_native_calls=0,
        packet010_manifest=MANIFEST,packet010_file_count=len(manifest['files']))


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args()
    out=Path(a.output).resolve()
    allowed=ROOT/'reports/mx_kaggle_20261026/private_exchange001/profile_binding001'
    out.relative_to(allowed)
    settings,evidence=recover();out.mkdir(parents=True,exist_ok=True)
    for name,value in [('SETTINGS_PARTIAL.json',settings),('EVIDENCE_MAP.json',evidence)]:
        with (out/name).open('x',encoding='utf-8') as f:
            json.dump(value,f,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps({'status':evidence['status'],'fields':len(evidence['settings_fields']),
        'historical_get_seconds':evidence['measured_historical']['windows_drive_get_seconds']}))


if __name__=='__main__':main()
