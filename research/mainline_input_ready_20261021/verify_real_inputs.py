"""Existing qualified raw -> real array consumer; actual incomplete-pool refusal.

CPU only, never an environment/model constructor. One-root diagnostic statistics
are deliberately separate from the still missing base24 training statistics.
"""
from collections import Counter
import argparse
import json
from pathlib import Path
import shutil
import sys
import tarfile
import time
import numpy as np

from research.pusht_round2_20261020_v1.export_dataset import packet
from research.pusht_act_pool_20261021.portable_unit.dataset_adapter import Dataset
from research.pusht_act_pool_20261021.portable_unit.manifest import verify, digest, sha
from research.pusht_act_pool_20261021.portable_unit.bundle import build
from research.pusht_act_pool_20261021.export import export_pool


ROOT=Path(__file__).resolve().parents[2]


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def input_path(name,original):
    local=ROOT/'inputs'/name
    return local if (ROOT/'KIT_MANIFEST.json').exists() else ROOT/original


def run(archive,output):
    started=time.monotonic();output=Path(output).resolve();output.relative_to((ROOT/'.runtime').resolve())
    if output.exists():raise FileExistsError('New diagnostic cache required')
    # This local, read-only sample verification has its own128MiB output cap.
    # It does not change the formal cloud export's8GiB disk floor.
    if shutil.disk_usage(output.parent).free<4*1024**3+128*1024**2:
        raise RuntimeError('Local verification reserve unavailable')
    commit=read(input_path('SAMPLE_COMMITTED.json','.runtime/pusht_pool_a160_20261021_v1/package_revision003/metadata/old_receipts/root_2036103000.COMMITTED.json'))
    if sha(archive)!=commit['sha256'] or Path(archive).stat().st_size!=commit['bytes']:
        raise ValueError('Existing source archive identity differs')
    output.mkdir();ep=output/'episodes/2036103000';ep.mkdir(parents=True)
    stem=commit['row']['stem']
    with tarfile.open(archive) as tf:
        trace=packet(tf,stem+'_trajectory');actions=np.asarray(trace['actions'],np.float32)
        q=np.asarray([s['joint_state'] for s in trace['states']],np.float32)
        times=np.asarray([s['time'] for s in trace['states']],np.float64);n=len(actions)
        if actions.shape!=(n,2) or q.shape!=(n+1,5) or len(times)!=n+1 or n!=commit['row']['steps']:
            raise ValueError('Actual source N/N+1 alignment differs')
        images={c:np.lib.format.open_memmap(ep/(c+'.npy'),mode='w+',dtype=np.uint8,
                    shape=(n+1,224,224,3)) for c in ('cam_top','cam_side')}
        for t in range(n+1):
            if time.monotonic()-started>180:raise TimeoutError('Local sample verification180s')
            frame=packet(tf,stem+'_initial' if t==0 else 'steps/'+stem+'_'+str(t).zfill(4))
            if not np.array_equal(frame['state']['joint_state'],trace['states'][t]['joint_state']):
                raise ValueError('Image/state timing anchor differs')
            for c,v in images.items():v[t]=frame['pixels'][c]
        for value in images.values():value.flush()
        del images
    for name,value in (('joint_state',q),('action_xy',actions),('time',times)):
        np.save(ep/(name+'.npy'),value,allow_pickle=False)
    row=dict(commit['row'],id='2036103000',split='train',
        arrays={k:(ep/(k+'.npy')).relative_to(output).as_posix()
                for k in ('cam_top','cam_side','joint_state','action_xy')})
    stats={key:dict(mean=value.mean(0).tolist(),std=np.maximum(value.std(0),1e-6).tolist())
           for key,value in (('state',q[:-1].astype(np.float64)),('action',actions.astype(np.float64)))}
    stats['images']=dict(mean=[.485,.456,.406],std=[.229,.224,.225])
    assets=[dict(relative_path=p.relative_to(output).as_posix(),size_bytes=p.stat().st_size,sha256=sha(p))
            for p in sorted(ep.iterdir())]
    manifest=dict(schema='doastra.round2.portable.v1',status='DIAGNOSTIC_ONLY_NOT_TRAINABLE',
                  episodes=[row],stats=stats,assets=assets,
                  statistics_scope='ONE_REAL_ROOT_DIAGNOSTIC_ONLY_NOT_BASE24')
    manifest['contract_id']=digest(manifest)
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8')
    verified=verify(output)
    dataset=Dataset(output,verified,['2036103000'])
    anchors=[0,n//2,n-1];batch=dataset.batch_numpy([(0,t) for t in anchors])
    if batch['action'].shape!=(3,16,2) or batch['observation.state'].shape!=(3,5):
        raise ValueError('Actual Dataset consumer shapes differ')
    if batch['action_is_pad'][-1].tolist()!=[False]+[True]*15:
        raise ValueError('Executed endpoint action padding differs')
    if any(not np.isfinite(value).all() for value in batch.values()):
        raise ValueError('Nonfinite actual model-input arrays')
    result=read(input_path('OLD_RESULT.json','reports/pusht_pool_a160_20261021_v1/attempt002/RESULT.json'))
    audit=read(input_path('OLD_RAW_ADMISSION.json','reports/pusht_pool_a160_20261021_v1/attempt002/OLD_RAW_ADMISSION.json'))['audits']
    contract=read(input_path('POOL_CONTRACT.json','plans/pusht_pool_a160_20261021_v1/CONTRACT.json'))
    try:
        export_pool(contract,result['units'],audit,{},output/'FORBIDDEN_96_EXPORT',time.time()+60)
    except ValueError as exc:export_rejection=str(exc)
    else:raise RuntimeError('Incomplete real pool was exported')
    qualified=[dict(r,id=str(r['root']),split='train') for r in result['units'] if r['status']=='QUALIFIED']
    small=sum(([r['id'] for r in qualified if r['condition']==condition][:12]
               for condition in ('home','target_x_p030')),[])
    candidate=dict(schema='doastra.round2.portable.v1',status='INPUT_FROZEN',line_id='mainline_pusht',
        verification_role='REAL99_EXPECTED_REFUSAL_NOT_TRAINING_MANIFEST',
        experiment=read(input_path('RECIPE_PROPOSAL.json','plans/pusht_act_pool_20261021/RECIPE_PROPOSAL.json')),episodes=qualified,
        data=dict(small_episode_ids=small,large_episode_ids=[r['id'] for r in qualified]),stats={},assets=[])
    draft=output/'REAL_INCOMPLETE_CANDIDATE.json';draft.write_text(json.dumps(candidate),encoding='utf8')
    try:build(draft,output/'FORBIDDEN_TRAINING_BUNDLE')
    except ValueError as exc:bundle_rejection=str(exc)
    else:raise RuntimeError('Incomplete real manifest admitted by bundle consumer')
    if (output/'FORBIDDEN_96_EXPORT').exists() or (output/'FORBIDDEN_TRAINING_BUNDLE').exists():
        raise RuntimeError('Refusal occurred after output creation')
    count=Counter(r['condition'] for r in qualified)
    report=dict(status='REAL_QUALIFIED_SAMPLE_CONSUMER_PASS_AND_REAL_INCOMPLETE_POOL_REFUSED',
        sample_root=2036103000,source_contract=commit['row']['source_contract'],source_archive_sha256=commit['sha256'],
        executed_actions=n,observation_count=n+1,raw_RGB224_frames=2*(n+1),anchors=anchors,
        actual_batch_shapes={k:list(v.shape) for k,v in batch.items()},manifest_assets_verified=len(assets),
        statistics_scope='ONE_REAL_ROOT_DIAGNOSTIC_ONLY_NOT_BASE24',real_qualified_counts=dict(count),
        exporter_rejection=export_rejection,bundle_consumer_rejection=bundle_rejection,
        refused_before_output_created=True,VM_calls=0,native_calls=0,GPU_calls=0,
        actual_new_training_data='NOT_ESTABLISHED',model_imports=[x for x in ('torch','mujoco') if x in sys.modules],
        elapsed_seconds=time.monotonic()-started,local_array_bytes=sum(a['size_bytes'] for a in assets))
    if report['model_imports']:raise RuntimeError('Unexpected model/native import')
    if report['local_array_bytes']>128*1024**2:raise RuntimeError('Local128MiB diagnostic cap')
    (output/'RESULT.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8');print(json.dumps(report))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.archive,a.output)
