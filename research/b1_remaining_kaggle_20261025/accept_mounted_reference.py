"""Independent raw-output audit for the frozen mounted-reference probe.

No dispatch, model construction, optimizer call or controller advancement.
An accepted reference probe never admits the 40000-update formal campaign.
"""
import argparse
import ast
from datetime import datetime,timezone
import io
import json
import math
from pathlib import Path
import random
import tarfile

from research.pusht_formal_act_20261024.portable_unit.manifest import read,sha,digest,atomic
from research.pusht_formal_act_20261024.portable_unit.state import fingerprint
from research.b1_exposure_screen_20261025.readback import read_archive
from research.b1_exposure_screen_20261025.provider_readback import code_identity
from .mounted_reference import SCOPE,ROLE
from .gpu_qualification import FIELDS
from .prepare_unit import TIMING
from .dataset_transport import validate
from .provider_lifecycle import normalize_ref,publish_exact
from .segment_operation import release_receipt

NOTEBOOK_SHA='2936225fa7a73520fb0d852a0ff7039989785a2086ab41b7a08265b34ac1eff3'


def finite(value):
    return type(value) in (int,float) and math.isfinite(value)


def source_identity(prepared,submission,snapshot,*,require_complete=True):
    prepared=Path(prepared);binding=read(prepared/'BINDING.json')
    if (binding['scope']!=SCOPE or binding['status']!='MOUNTED_REFERENCE_PREPARED_NOT_ADMITTED'
            or binding['timing']!=TIMING or binding['automatic_replay'] is not False
            or (binding['policy_constructions'],binding['validation_calls'],binding['optimizer_calls'],
                binding['formal_updates'],binding['native_calls'])!=(1,1,0,0,0)
            or sha(prepared/'notebook.ipynb')!=binding['notebook_sha256']
            or binding['notebook_sha256']!=NOTEBOOK_SHA):
        raise ValueError('Exact frozen mounted-reference preparation required')
    ref=normalize_ref(submission['ref']);kernel_id=submission['kernelId'];version=submission['versionNumber']
    if type(kernel_id) is not int or kernel_id<=0 or type(version) is not int or version!=1:
        raise ValueError('First unique provider version required')
    expected=code_identity(read(prepared/'notebook.ipynb'))
    notebook=read(prepared/'notebook.ipynb');pins=[]
    for cell in notebook['cells']:
        if cell['cell_type']!='code':continue
        code=cell['source'];code=''.join(code) if isinstance(code,list) else code
        for node in ast.walk(ast.parse(code)):
            if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='REFERENCE_PIN' for t in node.targets):
                pins.append(ast.literal_eval(node.value))
    if (pins!=[binding['pin']]
            or binding['target_runtime_revision_sha256']!=binding['pin']['target_runtime_revision_sha256']):
        raise ValueError('Prepared metadata differs from the actual frozen input pin')
    for side in ('before','after'):
        observed=snapshot[side]
        if ((observed['metadata']['id'],observed['metadata']['currentVersionNumber'])!=(kernel_id,version)
                or normalize_ref(observed['metadata']['ref'])!=ref
                or code_identity(json.loads(observed['blob']['source']))!=expected):
            raise ValueError('Provider source/version differs across terminal query')
    if require_complete and snapshot['status']['status']!='COMPLETE':raise ValueError('Provider is not COMPLETE')
    return binding,dict(kernel_id=kernel_id,version=version,ref=ref,
        notebook_sha256=binding['notebook_sha256'],code_identity_sha256=digest(expected),source_verified=True)


def supervisor(intent,ended,seconds,*,exact=False):
    allowance=intent['seconds'];elapsed=ended['elapsed_seconds']
    if (not finite(allowance) or allowance<=0 or allowance>seconds
            or (exact and allowance!=seconds) or intent['shutdown_grace']!=30
            or intent['automatic_replay'] is not False or ended['returncode']!=0
            or ended['timed_out'] is not False or ended['forced_kill'] is not False
            or not finite(elapsed) or not 0<=elapsed<=allowance+30):
        raise ValueError('Owned supervisor failed or exceeded its exact timing envelope')
    return elapsed


def raw_state(value,original,reference,claim,metric,terminal):
    """Compare all unchanged fields and validate the complete changed RNG state."""
    import numpy as np
    import torch
    if set(value)!=set(original):raise ValueError('Full capsule fields differ')
    for key in value:
        if key not in ('rng','elapsed','validation_history') and fingerprint(value[key])!=fingerprint(original[key]):
            raise ValueError('Reference training state changed: '+key)
    if ({k:fingerprint(original[k]) for k in FIELDS}!=reference['field_fingerprints']
            or {k:fingerprint(value[k]) for k in FIELDS}!=claim['field_fingerprints']):
        raise ValueError('Raw reference or output fingerprints differ')
    if (metric.get('step')!=2 or not finite(metric.get('l1'))
            or claim['validation_l1']!=metric['l1']
            or original['validation_history']!=[]
            or value['validation_history']!=[dict(step=2,l1=metric['l1'])]
            or not finite(value['elapsed'])
            or not original['elapsed']<=value['elapsed']<=original['elapsed']+terminal['elapsed_s']):
        raise ValueError('Validation history or cumulative elapsed differs')
    rng=value['rng'];prior=original['rng']
    if set(rng)!={'python','numpy','torch','cuda'} or len(rng['cuda'])!=1:
        raise ValueError('Full single-device RNG state required')
    for key in ('torch','cuda'):
        actual=[rng[key]] if key=='torch' else rng[key]
        previous=[prior[key]] if key=='torch' else prior[key]
        if len(actual)!=len(previous) or any(not isinstance(a,torch.Tensor) or a.dtype!=torch.uint8
            or a.shape!=b.shape for a,b in zip(actual,previous)):
            raise ValueError('RNG tensor schema differs')
    random.Random().setstate(rng['python'])
    np.random.RandomState().set_state(rng['numpy'])
    torch.Generator(device='cpu').set_state(rng['torch'])
    return {k:fingerprint(value[k]) for k in value}


def audit(prepared,packet,download,submission,snapshot,*,release=None):
    import torch
    prepared,packet,download=map(Path,(prepared,packet,download))
    binding,provider=source_identity(prepared,submission,snapshot)
    package=validate(packet);reference=read(packet/'B1_REFERENCE.json');pin=binding['pin']
    if (package['role']!=ROLE or package['scope']!=SCOPE or package['packet_id']!=binding['packet_id']
            or package['dataset_ref']!=binding['dataset_ref']
            or sha(packet/'B1_REFERENCE.json')!=pin['reference_sha256']
            or sha(packet/'state.pt')!=pin['capsule_sha256']
            or (packet/'state.pt').stat().st_size!=pin['capsule_bytes']
            or reference['target_runtime_revision_sha256']!=binding['target_runtime_revision_sha256']):
        raise ValueError('Exact frozen reference input required')
    archive=download/'RESULTS.tar';archive_receipt=read(download/'ARCHIVE.json')
    inventory,docs=read_archive(archive,archive_receipt)
    if any(Path(name).name=='STOP' or 'PARTIAL' in name for name in inventory):
        raise ValueError('STOP or partial artifact cannot qualify')
    elapsed=supervisor(docs['SUPERVISOR_INTENT.json'],docs['CHILD_EXIT.json'],1800,exact=True)
    for phase,seconds in [('setup',390),('input-verification',390),('archive-operation',90)]:
        elapsed+=supervisor(read(download/phase/'SUPERVISOR_INTENT.json'),
                            read(download/phase/'CHILD_EXIT.json'),seconds,exact=phase=='archive-operation')
    lease=read(download/'LEASE.json')
    if (lease['scope']!=SCOPE or lease['provider_seconds']!=2400 or lease['release_reserve_seconds']!=30
            or lease['target_runtime_revision_sha256']!=binding['target_runtime_revision_sha256']
            or not finite(lease['elapsed_seconds']) or not elapsed<=lease['elapsed_seconds']<2370):
        raise ValueError('Total measured envelope/release reserve differs')
    begin=docs['result/INTENT.json'];end=docs['result/TERMINAL.json'];owner=begin['owner']
    keys=('construction_attempts','restore_returns','validation_attempts','validation_returns','save_returns',
          'optimizer_calls','formal_updates','native_calls')
    expected=[('INTENT',(0,0,0,0,0,0,0,0)),('CONSTRUCTION_STARTED',(1,0,0,0,0,0,0,0)),
              ('RESTORED',(1,1,0,0,0,0,0,0)),('VALIDATION_STARTED',(1,1,1,0,0,0,0,0)),
              ('TERMINAL',(1,1,1,1,1,0,0,0))]
    for name,counts in expected:
        row=docs['result/'+name+'.json']
        if (row['scope']!=SCOPE or row['owner']!=owner or row['automatic_replay'] is not False
                or any(type(row[k]) is not int for k in keys) or tuple(row[k] for k in keys)!=counts):
            raise ValueError('Bounded reference operation counters/owner differ')
    if (end['status']!='COMPLETE' or owner['pid']!=docs['CHILD_STARTED.json']['pid']
            or type(owner['start_ticks']) is not int or owner['start_ticks']<=0
            or not isinstance(owner['boot_id'],str) or not owner['boot_id']
            or owner['boot_id']==reference['original_owner']['boot_id']
            or not finite(end['elapsed_s']) or not 0<=end['elapsed_s']<1800
            or end['elapsed_s']>docs['CHILD_EXIT.json']['elapsed_seconds']
            or docs['result/REFERENCE.json']!=reference or docs['result/RUNTIME.json']!=reference['runtime']):
        raise ValueError('Incomplete/foreign worker or runtime reference')
    claim=docs['result/QUALIFICATION.json']
    if (claim['scope']!=SCOPE or claim['status']!='MOUNTED_REFERENCE_LOCAL_PASS_NOT_FORMAL_ADMISSION'
            or claim['reference_sha256']!=pin['reference_sha256']
            or claim['target_runtime_revision_sha256']!=binding['target_runtime_revision_sha256']
            or (claim['optimizer_calls'],claim['formal_updates'],claim['native_calls'])!=(0,0,0)
            or claim['provider_persistence_verified'] is not False
            or claim['capsule']['step']!=2 or claim['capsule']['sha256']!=inventory['result/state.pt']):
        raise ValueError('Worker claim differs from bounded reference scope')
    with tarfile.open(archive) as stream:
        member=stream.getmember('result/state.pt')
        if member.size!=claim['capsule']['bytes']:raise ValueError('Saved capsule size differs')
        value=torch.load(io.BytesIO(stream.extractfile(member).read()),map_location='cpu',weights_only=False)
    original=torch.load(packet/'state.pt',map_location='cpu',weights_only=False)
    hashes=raw_state(value,original,reference,claim,docs['result/VALIDATION_RESULT.json'],end)
    release_hash=None
    if release is not None:
        release_receipt(release,{k:provider[k] for k in ('kernel_id','version','ref')})
        release_hash=sha(release)
    return dict(status='MOUNTED_REFERENCE_FULL_STATE_ACCEPTED_NOT_FORMAL_ADMISSION',
        scope=SCOPE,provider=provider,archive_sha256=sha(archive),archive_bytes=archive.stat().st_size,
        packet_id=package['packet_id'],reference_sha256=pin['reference_sha256'],
        capsule_sha256=inventory['result/state.pt'],raw_field_fingerprints=hashes,
        policy_constructions=1,validation_calls=1,optimizer_calls=0,formal_updates=0,native_calls=0,
        target_runtime_revision_sha256=binding['target_runtime_revision_sha256'],
        measured_reference_envelope_seconds=lease['elapsed_seconds'],
        mounted_reference_state_verified=True,resource_release_verified=release_hash is not None,
        release_receipt_sha256=release_hash,training_throughput_qualified=False,
        formal_campaign_admitted=False,drive_persistence_verified=False)


def main():
    p=argparse.ArgumentParser()
    for name in ('prepared','packet','download','submission','snapshot','destination'):
        p.add_argument('--'+name,required=True)
    p.add_argument('--release');a=p.parse_args()
    result=audit(a.prepared,a.packet,a.download,read(a.submission),read(a.snapshot),release=a.release)
    publish_exact(a.destination,result)
    print(json.dumps({k:result[k] for k in ('status','resource_release_verified','formal_campaign_admitted')}))


if __name__=='__main__':main()
