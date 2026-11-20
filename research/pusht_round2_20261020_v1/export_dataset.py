"""Audit a SEALED128-root cohort and export the fixed nested24/96 offline arrays.

Runs on the data-owning cloud VM after the native worker exits. It never opens
an environment, changes labels, fills missing roots or starts training.
"""
from pathlib import Path
from collections import Counter
import argparse
import hashlib
import io
import json
import shutil
import tarfile
import time
import os
import platform
import sys
import numpy as np
try:
    from pusht_r2.packet import decode, fingerprint
    from pusht_r2.support import read, sha, write
except ImportError:
    from research.matched_labeler.packet import decode, fingerprint
    from .support import read, sha, write
from .admission_audit import audit,require


def packet(tf,stem):
    meta=json.load(tf.extractfile(stem+'.json'));content=tf.extractfile(stem+'.npz').read()
    require(hashlib.sha256(content).hexdigest()==meta['archive_sha256'],'Export packet archive changed')
    with np.load(io.BytesIO(content),allow_pickle=False) as zipped:
        arrays={k:zipped[k] for k in zipped.files}
    require(fingerprint(meta['tree'],arrays)==meta['fingerprint'],'Export packet arrays changed')
    return decode(meta['tree'],arrays)


def export(contract,cohort,output,max_seconds=3600):
    started=time.monotonic();c=read(contract);cohort=Path(cohort);output=Path(output)
    if output.exists():raise FileExistsError('Do not overwrite an earlier dataset export')
    final=read(cohort/'FINAL_RESULT.json');exit_receipt=read(cohort/'OWNER_EXIT.json')
    if final['status'] not in {'COHORT_SEALED','INSUFFICIENT_QUALIFIED_DATA'}:
        raise RuntimeError('Complete finite cohort before selecting data; no running/paused prefix selection')
    if final['contract_id']!=c['contract_id'] or exit_receipt['status']!=final['status']:
        raise ValueError('Contract/exit binding differs')
    if final['completed']!=128 or final['not_run']!=0:
        raise ValueError('All registered attempts must have a sealed disposition')
    owner=read(cohort/'OWNER.json')
    if owner['pid']!=exit_receipt['pid'] or owner['contract_id']!=c['contract_id']:
        raise ValueError('Actual owner/exit identity mismatch')
    if sys.platform!='linux' or owner['host']!=platform.node():
        raise RuntimeError('Run dataset admission on the data-owning Linux VM; otherwise supply a separately qualified migration')
    if Path('/proc/'+str(owner['pid'])).exists():
        raise RuntimeError('Prior native PID still exists; verify identity/exit before data admission')
    output.mkdir(parents=True)
    cache=output.with_name(output.name+'_raw_cache');cache.mkdir(exist_ok=False)
    rows=[];attempts=[];audits=[];assets=[]
    def guard():
        if time.monotonic()-started>max_seconds:raise TimeoutError('Finite dataset audit/export wall cap')
        if shutil.disk_usage(output).free<8*1024**3:raise RuntimeError('Dataset export disk floor')
    def asset(path):
        assets.append(dict(relative_path=path.relative_to(output).as_posix(),size_bytes=path.stat().st_size,sha256=sha(path)))
    for u in c['collection_units']:
        guard();stem='root_'+str(u['root']);commit=cohort/(stem+'.COMMITTED.json')
        opened=cohort/(stem+'.OPENED.json')
        if not commit.exists():
            if opened.exists():attempts.append(dict(u,status='UNKNOWN',label_qualified=False,reason='Opened without complete durable raw archive'))
            else:attempts.append(dict(u,status='NOT_RUN',label_qualified=False))
            continue
        r=read(commit);row=r['row'];archive=cohort/r['archive']
        if row['root']!=u['root'] or row['condition']!=u['condition'] or row['source_contract']!=c['contract_id']:
            raise ValueError('Attempt/root/condition/source binding differs')
        cached=cache/r['archive'];shutil.copyfile(archive,cached)
        if cached.stat().st_size!=r['bytes'] or sha(cached)!=r['sha256']:
            raise ValueError('Durable raw archive identity differs; quarantine instead of relabeling')
        result=audit(cached,u['root'],c['contract_id']);audits.append(result)
        if result['original_status']!=row['status']:
            raise ValueError('Committed row/raw outcome mismatch')
        if result['label_qualified']!=(row['status']=='QUALIFIED'):
            raise ValueError('Raw label qualification differs from commit')
        rows.append(row);attempts.append(row)
    if len(attempts)!=128 or {r['root'] for r in attempts}!={u['root'] for u in c['collection_units']}:
        raise ValueError('Registered denominator differs')
    initial_ids=[r['initial_fingerprint'] for r in audits if 'initial_fingerprint' in r]
    require(len(initial_ids)==len(set(initial_ids)),'Repeated physical initial state in cohort')
    selected={condition:[r for r in rows if r['status']=='QUALIFIED' and r['condition']==condition]
              for condition in ('home','target_x_p030')}
    large=[r['root'] for condition in selected for r in selected[condition][:48]]
    small=[r['root'] for condition in selected for r in selected[condition][:12]]
    selection=(dict(large_roots=large,small_roots=small,source_contract=c['contract_id'],fit_roots=small)
               if all(len(v)>=48 for v in selected.values()) else None)
    write(output/'ATTEMPT_MANIFEST.json',dict(contract_id=c['contract_id'],registered=128,units=attempts))
    if selection is None:
        write(output/'DATA_QUALITY_REPORT.json',dict(status='INSUFFICIENT_QUALIFIED_DATA',
            outcomes=dict(Counter(r['status'] for r in attempts)),all_committed_raw_audits=audits,formal_updates=0))
        raise RuntimeError('Need48qualified percondition; no dose reduction or old-data fill')
    byroot={r['root']:r for r in rows};small=selection['small_roots'];large=selection['large_roots']
    if set(large)&set(c['holdout_roots']) or c['qualification_unit']['root'] in large:
        raise ValueError('Qualification/holdout leakage')
    episodes=[];qstats=[];astats=[];export_array_bytes=0
    for seed in large:
        guard();row=byroot[seed];receipt=read(cohort/(f'root_{seed}.COMMITTED.json'));archive=cache/receipt['archive']
        result=next(r for r in audits if r['root']==seed)
        if not result['label_qualified']:raise ValueError('Selected raw episode not qualified')
        dest=output/'episodes'/str(seed);dest.mkdir(parents=True)
        with tarfile.open(archive) as tf:
            trace=packet(tf,row['stem']+'_trajectory');actions=np.asarray(trace['actions'],np.float32)
            q=np.stack([s['joint_state'] for s in trace['states']]).astype(np.float32)
            times=np.asarray([s['time'] for s in trace['states']],np.float64)
            n=len(actions)
            reserve=(n+1)*2*224*224*3+q.nbytes+actions.nbytes+times.nbytes+4096
            if export_array_bytes+reserve>32*1024**3:
                raise RuntimeError('Frozen32GiB exported-array cap; no silent output expansion')
            if shutil.disk_usage(output).free<reserve+8*1024**3:
                raise RuntimeError('Insufficient space for this complete episode plus reserve')
            images={cam:np.lib.format.open_memmap(dest/(cam+'.npy'),mode='w+',dtype=np.uint8,
                      shape=(n+1,224,224,3)) for cam in ('cam_top','cam_side')}
            for index in range(n+1):
                if index%32==0:guard()
                frame=packet(tf,row['stem']+'_initial' if index==0 else 'steps/'+row['stem']+'_'+str(index).zfill(4))
                for cam in images:images[cam][index]=frame['pixels'][cam]
            for image in images.values():image.flush()
            del images
        np.save(dest/'joint_state.npy',q,allow_pickle=False);np.save(dest/'action_xy.npy',actions,allow_pickle=False)
        np.save(dest/'time.npy',times,allow_pickle=False)
        write(dest/'SOURCE_RECEIPT.json',dict(original_unit_receipt=receipt,raw_audit=result,
              original_absolute_path=row['run'],raw_archive=str(cohort/receipt['archive']),source_contract=c['contract_id']))
        for p in sorted(dest.iterdir()):asset(p)
        episodes.append(dict(id=str(seed),root=seed,condition=row['condition'],source='simulation_expert',
            source_contract=c['contract_id'],split='train',label_qualified=True,steps=n,
            initial_fingerprint=row['initial_fingerprint'],
            arrays={key:(dest/(key+'.npy')).relative_to(output).as_posix()
                    for key in ('cam_top','cam_side','joint_state','action_xy')},
            timestamps=(dest/'time.npy').relative_to(output).as_posix(),
            provenance_asset=(dest/'SOURCE_RECEIPT.json').relative_to(output).as_posix()))
        if seed in small:qstats.append(q[:-1].astype(np.float64));astats.append(actions.astype(np.float64))
        export_array_bytes+=reserve
        print(json.dumps(dict(event='RAW_EPISODE_AUDITED_EXPORTED',root=seed,steps=n,done=len(episodes),total=96)),flush=True)
    stats={}
    for name,parts in [('state',qstats),('action',astats)]:
        values=np.concatenate(parts)
        stats[name]=dict(mean=values.mean(0).tolist(),std=np.maximum(values.std(0),1e-6).tolist(),
                        count=len(values),source='Nestedbase24executedunpaddingtrainrows;terminalobservationexcluded')
    stats['images']=dict(mean=[.485,.456,.406],std=[.229,.224,.225],source='FixedImageNetpretrainedbackboneprocessor,notrefit')
    write(output/'BASE24_STATS.json',dict(fit_roots=small,stats=stats))
    write(output/'SELECTION_24_96.json',selection)
    write(output/'EPISODES.json',episodes)
    incomplete=sum(r['status'] in {'UNKNOWN','RESOURCE_CENSORED','NOT_RUN'} for r in attempts)
    quality=dict(status='SEALED_WITH_MISSING' if incomplete else 'SEALED_COMPLETE',contract_id=c['contract_id'],
                 registered=128,outcomes=dict(Counter(r['status'] for r in attempts)),
                 qualified_per_condition=dict(Counter(r['condition'] for r in rows if r['status']=='QUALIFIED')),
                 selected=96,base=24,all_committed_raw_audits=audits,elapsed_s=time.monotonic()-started,
                 estimand='Conditional on success-selected verified episodes from this fixed source',formal_updates=0,
                 persistence_tier='DRIVE_MOUNT_READBACK_ONLY_UNLESS_SEPARATELY_VERIFIED')
    write(output/'DATA_QUALITY_REPORT.json',quality)
    for name in ('ATTEMPT_MANIFEST.json','BASE24_STATS.json','SELECTION_24_96.json','EPISODES.json','DATA_QUALITY_REPORT.json'):
        asset(output/name)
    manifest=dict(schema='pusht-round2-audited-arrays-v1',status=quality['status'],contract_id=c['contract_id'],assets=assets)
    write(output/'DATASET_DIGEST.json',manifest)
    return manifest


def main():
    p=argparse.ArgumentParser();p.add_argument('--contract',type=Path,required=True)
    p.add_argument('--cohort',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();export(a.contract,a.cohort,a.output)


if __name__=='__main__':main()
