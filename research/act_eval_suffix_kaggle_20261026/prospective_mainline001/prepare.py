"""Root-only local packet preparation. No credentials, provider or scientific calls."""
import argparse
import json
from pathlib import Path
import shutil
from .relay import sha,context_check

ROOT=Path(__file__).resolve().parents[3]
COLD=ROOT/'.runtime/act_eval_suffix_20261024/single_chat_revision001/packet/cold'
PACKET=COLD.parent/'SOURCE_PACKET.tar'
PACKET_SHA='accdd7c11a31c60d8deb9faba18e3be002da1599cd7547e88f7ab5912fc2cb6f'
CONFIG_SHA='72f5a3739aaf9c46c5a42a77b1fa96eb837e082b58a9d98eb3ca17f9cb7519ce'

def stage_overlay(target):
    overlay=target/'overlay';files=[]
    for source in sorted(Path(__file__).parent.glob('*.py')):
        if source.name.startswith('test_') or source.name=='prepare.py':continue
        files.append(source)
    files.append(ROOT/'research/act_time_mix_20261021/formal_v1/cloud_entry.py')
    for source in files:
        destination=overlay/source.relative_to(ROOT);destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,destination)
    (overlay/'research/__init__.py').write_text("from pkgutil import extend_path\n__path__=extend_path(__path__,__name__)\n")
    with (target/'OVERLAY_SHA256.json').open('x') as f:
        json.dump({p.relative_to(overlay).as_posix():sha(p) for p in overlay.rglob('*.py')},f,indent=2)
    return overlay

def prepare(target,ref,nonce,wall,cap,evidence):
    target=Path(target).resolve();target.relative_to(ROOT)
    evidence=Path(evidence).resolve();evidence.relative_to(ROOT)
    context=dict(task_id='PUSHT-FORMAL-EVAL383-SUFFIX-20261024',endpoint=ref+'/version/1',
        notebook_uuid=nonce,source_packet_sha256=PACKET_SHA)
    context_check(context)
    if not 480<wall or not wall+10<=cap<=43200:raise ValueError('Explicit finite measured provider cap and10s closeout reserve required')
    if sha(PACKET)!=PACKET_SHA or sha(COLD/'CONFIG.json')!=CONFIG_SHA:raise ValueError('Original source packet differs')
    target.mkdir(parents=True,exist_ok=False)
    # Original cold packet has no grant, model states, or runtime outputs.
    if any(p.name in ('access.json','JOB_CONFIG.json') for p in COLD.rglob('*')):raise ValueError('Original cold input contaminated')
    shutil.copytree(COLD,target/'cold')
    stage_overlay(target)
    base='/tmp/act_mainline_'+nonce.replace('-','')
    cfg=dict(schema='act-mainline-prospective001.v1',context=context,source_packet_sha256=PACKET_SHA,
        config_sha256=CONFIG_SHA,cold=str(target/'cold'),worker_base=base,
        qualification_queries=4,eligible_episodes=376,preserved_failures=7,preserved_unknown=1,
        prior_qualification_queries_lower_bound=8,old_attempt_remaining_queries=0,retry=False,
        wall_seconds=wall,provider_cap_seconds=cap,provider_cap_evidence=str(evidence),
        provider_cap_evidence_sha256=sha(evidence))
    scope=Path(__file__).with_name('SCOPE.json');shutil.copyfile(scope,target/'cold/PROSPECTIVE_SCOPE.json')
    cfg.update(scope_sha256=sha(scope),scope_path=str(target/'cold/PROSPECTIVE_SCOPE.json'))
    def save(name,value):
        with (target/name).open('x',encoding='utf8') as f:json.dump(value,f,indent=2);f.write('\n')
    save('HOST_CONFIG.json',cfg)
    shutil.copyfile(evidence,target/'cold/PROVIDER_CAP_EVIDENCE.json')
    save('WORKER_CONFIG.json',dict(cfg,cold=base,provider_cap_evidence=base+'/PROVIDER_CAP_EVIDENCE.json',scope_path=base+'/PROSPECTIVE_SCOPE.json'))
    with (target/'cold/JOB_CONFIG.json').open('x') as f:json.dump(context,f,indent=2)
    save('ROOT_SUBMIT_REQUIREMENTS.json',dict(ref=ref,version=1,is_private=True,
        accelerator='NvidiaTeslaT4',enable_internet=True,max_run_time_seconds=cap,
        endpoint_kind='KAGGLE_REF_VERSION',notebook_uuid_kind='PROSPECTIVE_MAINLINE_RUN_NONCE_NOT_COLAB_UUID',
        provider_kernel_id=None,actual_boot_id=None,automatic_submit=False,
        pythonpath='ABSOLUTE_OVERLAY_ROOT:'+base,
        worker_command=['EXACT_EXISTING_PYTHON','-B','-m',
            'research.act_eval_suffix_kaggle_20261026.prospective_mainline001.runtime',
            'worker','--config','WORKER_CONFIG.json'],
        private_grant_delivery='ROOT_REQUIRED_SHORT_ACCESS_ONLY_OUTSIDE_SCIENTIFIC_OUTPUT',
        extra_inputs='Use existing exact-runtime and original indexed assets; do not reupload original model archives'))
    return target

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--target',required=True);p.add_argument('--ref',required=True)
    p.add_argument('--nonce',required=True);p.add_argument('--wall',type=int,required=True)
    p.add_argument('--provider-cap',type=int,required=True);p.add_argument('--cap-evidence',required=True)
    a=p.parse_args();print(prepare(a.target,a.ref,a.nonce,a.wall,a.provider_cap,a.cap_evidence))
