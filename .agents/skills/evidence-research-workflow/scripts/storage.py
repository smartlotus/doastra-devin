"""Exact-file stage retention: byte-identical hardlinks, verified gzip, registered caches.

Standard-library only. Plans are explicit, project-relative, and bound to closed
stage proofs. This does not discover candidates, own experiments, or infer authority.
"""
from pathlib import Path, PureWindowsPath
import csv
import gzip
import hashlib
import json
import os
import shutil
import stat
import time
import uuid


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda:f.read(1024**2),b''):h.update(data)
    return h.hexdigest()


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with temporary.open('x',encoding='utf8') as f:
        json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(temporary,path)


def inside(root,relative,exists=True):
    root=Path(root).resolve();text=str(relative)
    if not text or Path(text).is_absolute() or PureWindowsPath(text).drive or '..' in Path(text).parts:
        raise ValueError('Only project-relative exact paths are allowed')
    path=root/text
    path.resolve().relative_to(root)
    cursor=root
    for part in Path(text).parts:
        cursor=cursor/part
        if cursor.exists() or cursor.is_symlink():
            s=cursor.lstat()
            if stat.S_ISLNK(s.st_mode) or getattr(s,'st_file_attributes',0)&0x400:
                raise ValueError('Symlink/junction/reparse path refused')
    if exists and not path.is_file():raise ValueError('Exact regular file required: '+text)
    return path


def under(path,prefix):
    return path==prefix or path.startswith(prefix.rstrip('/')+'/')


def validate(root,plan):
    if plan['schema']!='stage-storage-v1' or not isinstance(plan.get('authority'),str) or not plan['authority'].strip():
        raise ValueError('Explicit stage-retention authority and schema required')
    for proof in plan['closed_stage_proofs']:
        p=inside(root,proof['path'])
        if sha(p)!=proof['sha256']:raise ValueError('Stage closure proof changed')
        obj=read(p)
        for key,expected in proof['expect'].items():
            value=obj
            for field in key.split('.'):value=value[field]
            if value!=expected:raise ValueError('Producer stage is not closed')
    if not plan['closed_stage_proofs']:raise ValueError('No producer closure proof')
    seen=set()
    for item in plan['items']:
        relative=Path(item['path']).as_posix()
        if relative in seen:raise ValueError('Duplicate item')
        seen.add(relative);inside(root,relative)
        if not any(under(relative,v) for v in plan['allowed_roots']):raise ValueError('Outside positive allowlist')
        if any(under(relative,v) for v in plan['protected_prefixes']):raise ValueError('Protected artifact')
        action=item['action']
        if action=='hardlink':
            canonical=Path(item['canonical']).as_posix();inside(root,canonical)
            if not any(under(canonical,v) for v in plan['allowed_roots']):raise ValueError('Canonical outside allowed roots')
            if any(under(canonical,v) for v in plan['protected_prefixes']):raise ValueError('Protected canonical artifact')
            if item['role']!='immutable_duplicate':raise ValueError('Only immutable duplicate hardlinks')
        elif action=='gzip':
            if item['role']!='cold_intermediate' or not item.get('restore_required_before_read'):
                raise ValueError('Cold intermediate and explicit restoration contract required')
        elif action=='drop_cache':
            if item['role']!='regenerable_cache' or not item.get('regenerate_command') or not item.get('inputs_sha256'):
                raise ValueError('Registered cache recipe and input hashes required')
            if Path(relative).suffix.lower() in {'.pt','.pth','.safetensors','.npy','.npz','.csv','.json','.jsonl','.md','.pdf'}:
                raise ValueError('Scientific artifacts cannot be classified as disposable caches')
            for source,h in item['inputs_sha256'].items():
                if sha(inside(root,source))!=h:raise ValueError('Cache regeneration input drift')
        else:raise ValueError('Unsupported action')


def item_signature(path):
    s=path.stat();return (s.st_size,s.st_mtime_ns,s.st_ino,s.st_dev)


def checked(path,item):
    signature=item_signature(path)
    if signature[0]!=item['bytes'] or sha(path)!=item['sha256'] or item_signature(path)!=signature:
        raise ValueError('Candidate changed since inventory')
    return signature


def apply(root,plan,output,guard=lambda:None,cache_admission=None):
    root=Path(root).resolve();output=inside(root,output,exists=False)
    if output.exists():raise FileExistsError('Existing operation is not replayed; inspect journal')
    validate(root,plan);guard()
    for item in plan['items']:
        if item['action']=='drop_cache' and (cache_admission is None or cache_admission(root,item) is not True):
            raise ValueError('Cache disposal disabled without exact project adapter regeneration acceptance')
    output.mkdir(parents=True)
    lock=root/'.artifact-storage.lock'
    with lock.open('x',encoding='utf8') as f:json.dump(dict(pid=os.getpid(),operation=plan['id']),f)
    started=time.monotonic();results=[];before=shutil.disk_usage(root).free
    def limits():
        if time.monotonic()-started>plan['max_wall_s']:raise TimeoutError('Maintenance wall cap')
        if shutil.disk_usage(root).free<plan['free_floor_bytes']:raise RuntimeError('Maintenance free-floor admission')
        if any(inside(root,p,exists=False).exists() for p in plan.get('stop_paths',[])):
            raise RuntimeError('STOP suppresses maintenance; current original retained unless already committed')
    def journal(record):
        with (output/'JOURNAL.jsonl').open('a',encoding='utf8') as f:
            f.write(json.dumps(record,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
        committed=len(results)+(record['status']!='PREPARED')
        atomic(output/'STATUS.json',dict(operation=plan['id'],pid=os.getpid(),phase=record.get('event',record['status']),
            path=record['path'],committed=committed,planned=len(plan['items']),updated_unix=time.time()))
    try:
        atomic(output/'PLAN.json',plan)
        with (output/'JOURNAL.jsonl').open('x',encoding='utf8') as f:f.flush();os.fsync(f.fileno())
        for index,item in enumerate(plan['items']):
            limits()
            validate(root,dict(plan,items=plan['items'][index:]));guard()
            source=inside(root,item['path']);signature=checked(source,item)
            if shutil.disk_usage(root).free<plan['free_floor_bytes']:raise RuntimeError('Maintenance free-floor admission')
            record=dict(path=item['path'],action=item['action'],sha256=item['sha256'],original_bytes=item['bytes'],
                original_mtime_ns=signature[1],original_mode=source.stat().st_mode,status='PREPARED',
                canonical=item.get('canonical'),retained_bytes=item['bytes'],logical_saved_bytes=0)
            journal(record)
            if item['action']=='hardlink':
                canonical=inside(root,item['canonical'])
                if os.path.samefile(source,canonical):record['status']='ALREADY_SHARED'
                else:
                    if canonical.stat().st_dev!=source.stat().st_dev or sha(canonical)!=item['sha256']:
                        raise ValueError('Hardlink requires byte-identical same-volume canonical')
                    if source.stat().st_nlink!=1:raise ValueError('Unexpected existing alias group; no uncertain space claim')
                    temporary=source.with_name(source.name+'.'+uuid.uuid4().hex+'.link')
                    os.link(canonical,temporary)
                    if sha(temporary)!=item['sha256'] or item_signature(source)!=signature:
                        temporary.unlink();raise ValueError('Identity changed before atomic link replacement')
                    journal(dict(**record,event='VERIFIED_LINK_READY',temporary=str(temporary.relative_to(root))))
                    os.replace(temporary,source)
                    # Closed immutable aliases are read-only: future writers must
                    # materialize a new independent file/lineage before editing.
                    os.chmod(canonical,stat.S_IREAD)
                    if not os.path.samefile(source,canonical) or sha(source)!=item['sha256']:
                        raise ValueError('Hardlink readback failed; preserve journal')
                    record.update(status='SHARED_IMMUTABLE_BYTES',retained_bytes=0,logical_saved_bytes=item['bytes'])
            elif item['action']=='gzip':
                archive=output/(hashlib.sha256(item['path'].encode()).hexdigest()+'.gz')
                if shutil.disk_usage(root).free<plan['free_floor_bytes']+item['bytes']+1024**2:
                    raise RuntimeError('Insufficient bounded same-disk archive temporary headroom')
                with source.open('rb') as src,archive.open('xb') as raw:
                    with gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0,compresslevel=3) as dst:
                        for data in iter(lambda:src.read(1024**2),b''):
                            limits();dst.write(data)
                    raw.flush();os.fsync(raw.fileno())
                h=hashlib.sha256();decoded=0
                with gzip.open(archive,'rb') as f:
                    for data in iter(lambda:f.read(1024**2),b''):limits();h.update(data);decoded+=len(data)
                if h.hexdigest()!=item['sha256'] or decoded!=item['bytes'] or item_signature(source)!=signature:
                    raise ValueError('Archive roundtrip differs; original retained')
                record.update(archive=str(archive.relative_to(root)),archive_sha256=sha(archive))
                journal(dict(**record,event='VERIFIED_ARCHIVE_ORIGINAL_RETAINED'))
                if item['bytes']-archive.stat().st_size<plan.get('minimum_archive_gain_bytes',1024**2):
                    archive.unlink();record.update(status='NO_COMPRESSION_GAIN_ORIGINAL_KEPT',archive=None)
                else:
                    source.unlink();record.update(status='LOSSLESS_COLD_ARCHIVE',retained_bytes=archive.stat().st_size,
                        logical_saved_bytes=item['bytes']-archive.stat().st_size)
            else:
                checked(source,item);source.unlink()
                record.update(status='REGISTERED_CACHE_REMOVED',retained_bytes=0,logical_saved_bytes=item['bytes'],
                    regenerate_command=item['regenerate_command'],inputs_sha256=item['inputs_sha256'])
            record['after_disk_free_bytes']=shutil.disk_usage(root).free;journal(record);results.append(record)
        with (output/'FILES.csv').open('w',newline='',encoding='utf8') as f:
            cols=['path','action','status','sha256','original_bytes','retained_bytes','logical_saved_bytes','canonical','archive','original_mtime_ns','original_mode']
            writer=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore');writer.writeheader();writer.writerows(results)
            f.flush();os.fsync(f.fileno())
        report=dict(status='COMPLETE',operation=plan['id'],items=results,wall_s=time.monotonic()-started,
            free_before_bytes=before,free_after_bytes=shutil.disk_usage(root).free,
            logical_reclaimed_bytes=sum(v['logical_saved_bytes'] for v in results),
            inventory_sha256=sha(output/'FILES.csv'),journal_sha256=sha(output/'JOURNAL.jsonl'),
            note='Device free delta includes concurrent users; logical savings count unique former allocations, not deleted scientific content')
        atomic(output/'RESULT.json',report)
        return report
    except BaseException as error:
        atomic(output/'ERROR.json',dict(status='PARTIAL_OR_REFUSED_NO_AUTOMATIC_RETRY',error=repr(error),
            committed_items=results,wall_s=time.monotonic()-started));raise
    finally:
        if lock.exists() and read(lock).get('operation')==plan['id']:lock.unlink()


def completion(root,output):
    folder=inside(root,output,exists=False)
    if (folder/'ERROR.json').exists():raise ValueError('Maintenance ERROR overrides terminal result')
    result=read(folder/'RESULT.json')
    if result['status']!='COMPLETE' or sha(folder/'FILES.csv')!=result['inventory_sha256'] or sha(folder/'JOURNAL.jsonl')!=result['journal_sha256']:
        raise ValueError('Maintenance inventory/journal completion mismatch')
    return result


def reconcile_link(root,plan,record,output,guard=lambda:None):
    """Explicit reconciliation, not replay: inspect an interrupted replacement."""
    validate(root,plan);guard()
    item=next(v for v in plan['items'] if v['path']==record['path'])
    if item['action']!='hardlink' or item['canonical']!=record['canonical'] or item['sha256']!=record['sha256']:
        raise ValueError('Interrupted record does not match admitted plan')
    source=inside(root,item['path']);canonical=inside(root,item['canonical'])
    if sha(source)!=item['sha256'] or sha(canonical)!=item['sha256']:raise ValueError('Interrupted link byte identity differs')
    recovered=dict(record,reconciled=True)
    if os.path.samefile(source,canonical):
        os.chmod(canonical,stat.S_IREAD)
        if source.stat().st_mode&stat.S_IWRITE:raise ValueError('Shared alias not read-only')
        recovered.update(status='SHARED_IMMUTABLE_BYTES',event='RECOVERED_COMMITTED_LINK_NO_REPLAY',
            canonical_inode=canonical.stat().st_ino,source_inode=source.stat().st_ino)
    else:
        recovered.update(status='ORIGINAL_INDEPENDENT_FILE_PRESERVED_NO_REPLAY')
    target=inside(root,output,exists=False)
    if target.exists():raise FileExistsError(target)
    atomic(target,recovered);return recovered


def restore(root,record,destination,free_floor_bytes=0):
    """Restore exact bytes to a NEW project path; never overwrite a live input."""
    root=Path(root).resolve();target=inside(root,destination,exists=False)
    if target.exists():raise FileExistsError(target)
    if shutil.disk_usage(root).free<record['original_bytes']+free_floor_bytes:
        raise RuntimeError('Restore temporary/free-floor admission')
    target.parent.mkdir(parents=True,exist_ok=True)
    if record['status']=='LOSSLESS_COLD_ARCHIVE' or record.get('event')=='VERIFIED_ARCHIVE_ORIGINAL_RETAINED':
        source=inside(root,record['archive'])
        if sha(source)!=record['archive_sha256']:raise ValueError('Archive changed')
        opener=lambda:gzip.open(source,'rb')
    elif record['status']=='SHARED_IMMUTABLE_BYTES':
        source=inside(root,record['canonical']);opener=lambda:source.open('rb')
    else:raise ValueError('This record is not a recoverable byte archive')
    temporary=target.with_name(target.name+'.'+uuid.uuid4().hex+'.tmp')
    with opener() as src,temporary.open('xb') as dst:
        for data in iter(lambda:src.read(1024**2),b''):
            if shutil.disk_usage(root).free<free_floor_bytes:raise RuntimeError('Restore free-floor limit')
            dst.write(data)
        dst.flush();os.fsync(dst.fileno())
    if temporary.stat().st_size!=record['original_bytes'] or sha(temporary)!=record['sha256']:
        raise ValueError('Restore hash differs; target not committed')
    os.link(temporary,target);temporary.unlink()  # Atomic absent-target commit; never replace another writer's file.
    os.utime(target,ns=(record['original_mtime_ns'],record['original_mtime_ns']))
    return dict(path=str(target.relative_to(root)),sha256=sha(target),status='RESTORED_EXACT_BYTES_NEW_PATH')
