"""One direct Linux native owner, durable per-root receipts and no replay."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import tarfile
import time
import traceback
from .support import NativeBudget, Closed, read, write, sha, caps


def verify_package(root):
    c=read(root/'ROUND2_CONTRACT.json')
    digest=hashlib.sha256(json.dumps({k:v for k,v in c.items() if k!='contract_id'},sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if digest!=c['contract_id']: raise ValueError('Contract digest differs')
    for a in c['assets']:
        p=root/a['path']; p.resolve().relative_to(root.resolve())
        if not p.is_file() or p.stat().st_size!=a['bytes'] or sha(p)!=a['sha256']:
            raise ValueError('Frozen source/asset differs: '+a['path'])
    return c


def seal_unit(folder, durable, name, row):
    """Persist all raw evidence before the row can enter the dataset."""
    inventory=[dict(path=p.relative_to(folder).as_posix(),bytes=p.stat().st_size,sha256=sha(p))
               for p in sorted(folder.rglob('*')) if p.is_file()]
    write(folder/'ARTIFACT_MANIFEST.json',inventory)
    archive=folder.parent/(name+'.tar')
    with tarfile.open(archive,'x') as tf:
        for p in sorted(folder.rglob('*')):
            if p.is_file(): tf.add(p,arcname=p.relative_to(folder).as_posix(),recursive=False)
    digest=sha(archive)
    destination=durable/(name+'.tar')
    if destination.exists(): raise FileExistsError('Durable unit identity already used')
    temporary=durable/('.'+name+'.tar.partial')
    with archive.open('rb') as src,temporary.open('xb') as out:
        shutil.copyfileobj(src,out,1024**2);out.flush();os.fsync(out.fileno())
    if sha(temporary)!=digest: raise ValueError('Drive unit archive readback differs')
    temporary.rename(destination)
    receipt=dict(schema='pusht-unit-commit-v1',row=row,archive=destination.name,
                 sha256=digest,bytes=destination.stat().st_size,files=len(inventory)+1)
    write(durable/(name+'.COMMITTED.json'),receipt)
    if sha(destination)!=digest: raise ValueError('Committed archive drift')
    return receipt


def one_unit(c,root,local,durable,unit,ordinal,wall_s,mode,seen_fingerprints=()):
    from .attempt import collect_attempt
    from .world import World
    from .packet import load
    name=f"root_{unit['root']}"
    # Opening is durable and irreversible before model/reset/physics/render.
    write(durable/(name+'.OPENED.json'),dict(root=unit['root'],unit=unit,
          contract_id=c['contract_id'],mode=mode,pid=os.getpid(),opened_wall=time.time(),
          reserved_wall_s=wall_s,native_caps=caps(),no_replay=True))
    folder=local/name
    b=NativeBudget(folder,dict(c,scene=str(root/c['scene'])),wall_s,[durable/'STOP'])
    world=None; started=time.monotonic()
    try:
        world=World(b.c,b)
        row=collect_attempt(world,b,unit,ordinal)
        if row['initial_fingerprint'] in seen_fingerprints:
            raise ValueError('Duplicate initial physical identity within the registered cohort')
        audit=b.audit()
        stem=folder/('unit_'+str(ordinal))
        initial,_=load(stem.with_name(stem.name+'_initial'))
        for camera in ('cam_top','cam_side'):
            pixels=initial['pixels'][camera]
            if pixels.shape!=(224,224,3) or str(pixels.dtype)!='uint8' or float(pixels.std())==0:
                raise ValueError('Initial raw RGB health/shape failed')
        if row['label_qualified'] and (row['held_controls']!=10 or not row['replay_ok']):
            raise ValueError('Qualified label lacks hold/replay')
        row.update(status='QUALIFIED' if row['label_qualified'] else
                   ('RESOURCE_CENSORED' if row['outcome']=='RESOURCE_CENSORED' else 'LABEL_FAIL'),
                   source='simulation_expert',source_contract=c['contract_id'],
                   native_audit=audit,elapsed_s=time.monotonic()-started,
                   native_charged=dict(b.used),native_confirmed=dict(b.confirmed))
    except BaseException as exc:
        b.persist()
        classification='RESOURCE_CENSORED' if isinstance(exc,Closed) and b.pending is None else 'UNKNOWN'
        row=dict(**unit,status=classification,label_qualified=False,
                 error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc(),
                 source_contract=c['contract_id'],elapsed_s=time.monotonic()-started,
                 native_charged=dict(b.used),native_confirmed=dict(b.confirmed),
                 pending=b.pending,no_replay=True)
    finally:
        try:
            if world is not None: world.close()
        except BaseException as exc:
            row=dict(**unit,status='UNKNOWN',label_qualified=False,error='Native teardown: '+str(exc),
                     native_charged=dict(b.used),no_replay=True)
    write(folder/'UNIT_RESULT.json',row)
    receipt=seal_unit(folder,durable,name,row)
    print(json.dumps(dict(event='UNIT_SEALED',root=unit['root'],status=row['status'],
                          elapsed_s=row.get('elapsed_s'),bytes=receipt['bytes'])),flush=True)
    return receipt


def select(rows):
    selected={k:[] for k in ('home','target_x_p030')}
    for row in rows:
        if row['status']=='QUALIFIED': selected[row['condition']].append(row)
    if any(len(v)<48 for v in selected.values()): return None
    large=[r for k in selected for r in selected[k][:48]]
    small=[r for k in selected for r in selected[k][:12]]
    assert len({r['root'] for r in large})==96
    assert len({r['initial_fingerprint'] for r in large})==96
    return dict(large_roots=[r['root'] for r in large],small_roots=[r['root'] for r in small],
                source_contract=large[0]['source_contract'],fit_roots=[r['root'] for r in small])


def run(root,local,durable,mode,resume=False):
    root=Path(root).resolve(); local=Path(local).resolve(); durable=Path(durable).resolve()
    if sys.platform!='linux': raise RuntimeError('New producer requires the qualified Linux runtime')
    c=verify_package(root)
    os.environ['MUJOCO_GL']=c['render_backend'];os.environ['PYOPENGL_PLATFORM']=c['render_backend']
    os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
    if not durable.parent.is_dir(): raise FileNotFoundError('Mount own Drive before launch')
    durable.mkdir(exist_ok=True); local.mkdir(parents=True,exist_ok=True)
    owner=durable/'OWNER.json'; previous=read(owner) if owner.exists() else None
    if previous is not None:
        if not resume or not (durable/'OWNER_EXIT.json').exists():
            raise RuntimeError('Existing or unknown owner; never duplicate launch or replay')
        prior=read(durable/'OWNER_EXIT.json')
        if prior['status']!='PAUSED' or prior['contract_id']!=c['contract_id']:
            raise RuntimeError('Only clean PAUSED episode-boundary state can resume')
        owner.rename(durable/('OWNER_'+str(previous['started_wall'])+'.json'))
        (durable/'OWNER_EXIT.json').rename(durable/('OWNER_EXIT_'+str(previous['started_wall'])+'.json'))
    write(owner,dict(pid=os.getpid(),host=platform.node(),started_wall=time.time(),contract_id=c['contract_id'],mode=mode))
    started=time.monotonic(); rows=[]; spent=0.; output_bytes=0; status='UNKNOWN'; error=None
    if resume:
        state=read(durable/'STATE.json');rows=state['rows'];spent=state['active_wall_s'];output_bytes=state['raw_bytes']
    try:
        if mode=='qualification':
            result=one_unit(c,root,local,durable,c['qualification_unit'],0,c['qualification_wall_s'],mode)
            rows=[result['row']];output_bytes=result['bytes']
            status='PASS_FULL_LINUX_PRODUCER_UNIT' if rows[0]['status']=='QUALIFIED' else 'PRODUCER_QUALIFICATION_NOT_ESTABLISHED'
            if time.monotonic()-started>c['qualification_wall_s']: status='QUALIFICATION_TOTAL_TIME_CAP'
        else:
            qualification=read(durable.parent/'qualification'/'FINAL_RESULT.json')
            if qualification['status']!='PASS_FULL_LINUX_PRODUCER_UNIT' or qualification['contract_id']!=c['contract_id']:
                raise RuntimeError('Actual full producer qualification required')
            for ordinal in range(len(rows),128):
                if (durable/'STOP').exists() or time.monotonic()-started>=c['session_wall_s']:
                    status='PAUSED';break
                if spent+time.monotonic()-started>=c['collection_active_wall_s']:
                    status='INCOMPLETE_COLLECTION_TIME_CAP';break
                if output_bytes+2*1024**3>c['output_cap_bytes']:
                    status='INCOMPLETE_STORAGE_CAP';break
                remaining=c['collection_active_wall_s']-spent-(time.monotonic()-started)
                receipt=one_unit(c,root,local,durable,c['collection_units'][ordinal],ordinal,
                                 min(c['unit_wall_s'],remaining),mode,
                                 {r['initial_fingerprint'] for r in rows if 'initial_fingerprint' in r})
                rows.append(receipt['row']);output_bytes+=receipt['bytes']
                write(durable/'STATE.json',dict(status='RUNNING',contract_id=c['contract_id'],rows=rows,
                      active_wall_s=spent+time.monotonic()-started,raw_bytes=output_bytes),replace=True)
                # A sealed UNKNOWN is kept in the denominator. The exited unit
                # has no remaining native writer; continue only with a NEW root.
            else: status='COHORT_SEALED' if select(rows) else 'INSUFFICIENT_QUALIFIED_DATA'
            selection=select(rows)
            if selection:
                write(durable/'SELECTION_24_96.json',selection)
    except BaseException as exc:
        status='INCOMPLETE_ENGINEERING';error=dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc())
    finally:
        total=spent+time.monotonic()-started
        result=dict(status=status,contract_id=c['contract_id'],mode=mode,rows=rows,error=error,
                    registered=1 if mode=='qualification' else 128,completed=len(rows),
                    qualified=sum(r['status']=='QUALIFIED' for r in rows),
                    unknown=sum(r['status']=='UNKNOWN' for r in rows),
                    not_run=(1 if mode=='qualification' else 128)-len(rows),
                    active_wall_s=total,raw_bytes=output_bytes,formal_updates=0,
                    stop_semantics='Pause only between complete native attempts; interrupted opened root never replays')
        write(durable/'STATE.json',dict(result,rows=rows),replace=True)
        registry=[c['qualification_unit']] if mode=='qualification' else c['collection_units']
        observed={r['root']:r for r in rows}
        write(durable/'ATTEMPT_MANIFEST.json',dict(contract_id=c['contract_id'],
              units=[observed.get(u['root'],dict(u,status='NOT_RUN',label_qualified=False)) for u in registry]),replace=True)
        write(durable/'OWNER_EXIT.json',dict(status=status,contract_id=c['contract_id'],pid=os.getpid(),exited_wall=time.time()))
        if status!='PAUSED': write(durable/'FINAL_RESULT.json',result)
        print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2),flush=True)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--local',type=Path,required=True);p.add_argument('--durable',type=Path,required=True)
    p.add_argument('--mode',choices=['qualification','collect'],required=True);p.add_argument('--resume',action='store_true')
    a=p.parse_args();r=run(a.root,a.local,a.durable,a.mode,a.resume)
    if r['status'] not in {'PASS_FULL_LINUX_PRODUCER_UNIT','COHORT_SEALED','PAUSED'}: raise SystemExit(1)


if __name__=='__main__': main()
