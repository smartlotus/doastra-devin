"""Recover tiny metadata from a fully verified saved TAR stream; never allocate."""
from pathlib import Path,PurePosixPath
import argparse,hashlib,io,json,sys,tarfile,time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from research.pusht_dataset192_export_fix_20261023.sharded import validate,SCHEMA
from research.pusht_dataset192_export_fix_20261023.download import save,sha
from research.pusht_dataset192_export_fix_20261023.readback_boundary import ReadbackBoundary


class Stream:
    def __init__(self,blocks):self.blocks=iter(blocks);self.buffer=bytearray();self.ended=False
    def read(self,n):
        if n<0:raise ValueError('Unbounded read refused')
        while len(self.buffer)<n and not self.ended:
            try:self.buffer.extend(next(self.blocks))
            except StopIteration:self.ended=True
        result=bytes(self.buffer[:n]);del self.buffer[:n];return result


def read_and_extract(descriptor,api_factory,boundary,output,expected):
    validate(descriptor);output=Path(output);output.mkdir(exist_ok=False)
    total=hashlib.sha256();count=0;completed=[]
    def blocks():
        nonlocal count
        for part in descriptor['parts']:
            boundary.ensure();boundary.inflight=True;response=None
            checksum=hashlib.sha256();size=0
            try:
                api=api_factory();response=api.request('GET','https://www.googleapis.com/drive/v3/files/'+part['file_id'],
                    params={'alt':'media'},headers={'Accept-Encoding':'identity','Cache-Control':'no-cache'},stream=True)
                if response.status_code!=200:raise ValueError('Full part GET required')
                if response.headers.get('Content-Encoding','identity')!='identity':raise ValueError('Unexpected content encoding')
                length=response.headers.get('Content-Length')
                if length is not None and int(length)!=part['bytes']:raise ValueError('Provider part length header differs')
                for block in response.iter_content(1024*1024):
                    if not block:continue
                    size+=len(block);count+=len(block)
                    if size>part['bytes']:raise ValueError('Provider part too long')
                    checksum.update(block);total.update(block);yield block
                if size!=part['bytes'] or checksum.hexdigest()!=part['sha256']:
                    raise ValueError('Independent part full SHA/size differs')
                completed.append(dict(index=part['index'],bytes=size,sha256=checksum.hexdigest()))
                save(output/('PART_'+str(part['index']).zfill(4)+'.json'),completed[-1])
            finally:
                if response is not None:response.close()
                boundary.inflight=False
    iterator=blocks();stream=Stream(iterator);found=set();seen_members=set()
    try:
        with tarfile.open(fileobj=stream,mode='r|') as archive:
            for member in archive:
                path=PurePosixPath(member.name)
                if (not member.isfile() or path.is_absolute() or '..' in path.parts or
                        '\\' in member.name or ':' in member.name or member.name in seen_members):
                    raise ValueError('Unsafe or duplicate TAR member')
                seen_members.add(member.name)
                if member.name not in ('manifest.json','ADMISSION_RECEIPT.json'):continue
                if member.name in found or not member.isfile() or not 0<member.size<=4*1024*1024:
                    raise ValueError('Tiny unique metadata member required')
                raw=archive.extractfile(member).read()
                if len(raw)!=member.size:raise ValueError('Metadata member truncated')
                with (output/(member.name+'.unverified')).open('xb') as f:f.write(raw)
                found.add(member.name)
        # TAR's end markers precede padding; consume ALL provider bytes before PASS.
        while stream.read(1024*1024):pass
        if count!=descriptor['artifact']['bytes'] or total.hexdigest()!=descriptor['artifact']['sha256']:
            raise ValueError('Original whole TAR full SHA/size differs')
        if found!={'manifest.json','ADMISSION_RECEIPT.json'}:raise ValueError('Actual metadata members missing')
        manifest_path=output/'manifest.json.unverified';receipt_path=output/'ADMISSION_RECEIPT.json.unverified'
        manifest=json.loads(manifest_path.read_bytes());receipt=json.loads(receipt_path.read_bytes())
        if sha(manifest_path)!=expected['manifest_sha256'] or receipt!=expected:
            raise ValueError('Saved metadata differs from original scientific receipt')
        raw=json.dumps({k:v for k,v in manifest.items() if k!='contract_id'},sort_keys=True,
                       ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf8')
        if (manifest.get('contract_id')!=hashlib.sha256(raw).hexdigest() or
                manifest.get('schema')!='doastra.round2.portable.v1' or len(manifest.get('episodes',[]))!=96):
            raise ValueError('Portable scientific manifest identity differs')
        manifest_path.rename(output/'manifest.json');receipt_path.rename(output/'ADMISSION_RECEIPT.json')
        result=dict(status='SAVED_TAR_ALL_PARTS_FULL_SHA_AND_METADATA_RECOVERED',bytes=count,sha256=total.hexdigest(),
                    verified_parts=len(completed),manifest_sha256=sha(output/'manifest.json'),
                    admission_sha256=sha(output/'ADMISSION_RECEIPT.json'),large_local_cache=False)
        save(output/'RESULT.json',result);return result
    except Exception as exc:
        save(output/'FAILED.json',dict(status='GET_ONLY_RECOVERY_INCOMPLETE',error_type=type(exc).__name__,
             verified_parts=len(completed),streamed_bytes=count,no_admission=True,VM_calls=0))
        raise
    finally:iterator.close()


def recover(binding,output):
    from research.pusht_dataset192_export_fix_20261023 import host_v4 as host
    from scripts.colab_maintenance_20261021.storage.mainline_access_v4 import export_mainline
    from scripts.colab_maintenance_20261021.storage.readonly_drive import create
    from scripts.colab_maintenance_20261021.runtime.capture import protect
    read=lambda p:json.loads(Path(p).read_bytes())
    b,inputs,_=host.validate(binding,require_access=False);run=Path(b['run_dir'])
    released=read(run/'CONTROLLER_FINAL.json')['release'];owned=read(run/'BINDING.json')
    final=read(run/'REMOTE_FINAL.json');ended=read(run/'REMOTE_JOB_EXIT.json')
    if (released['status']!='RELEASE_CONFIRMED' or ended['exit_code']!=0 or
            any(final[k]!=owned[k] or released[k]!=owned[k] for k in ('endpoint','notebook_uuid'))):
        raise ValueError('Exact saved child outcome/release required')
    admission=host.accept(final,inputs);ref=final['artifact']
    output=Path(output).resolve();output.relative_to(ROOT/'reports/pusht_dataset192_export_fix_20261023')
    output.mkdir(parents=True,exist_ok=False);private=output/'.private';private.mkdir();protect(private)
    initial=private/'initial_access.json';initial.write_bytes(Path(b['access_path']).read_bytes())
    boundary=ReadbackBoundary(initial,private,export_mainline,protect)
    def api():return create(ROOT/b['drive_transport_path'],b['original_drive_transport_sha256'],boundary.active,
                           session=host.base_host.transport.plain_session())
    save(output/'INTENT.json',dict(binding_sha256=sha(binding),source_final_sha256=sha(run/'REMOTE_FINAL.json'),
         source_release_sha256=sha(run/'CONTROLLER_FINAL.json'),VM_calls=0,provider_writes=0))
    boundary.ensure();raw=io.BytesIO();d=ref['descriptor']
    if not 0<d['bytes']<=256*1024:raise ValueError('Bounded actual descriptor required')
    if api().verify_bytes(d['file_id'],d['sha256'],d['bytes'],raw)!=d['bytes']:raise ValueError('Descriptor length differs')
    descriptor=json.loads(raw.getvalue())
    if descriptor.get('transport_schema')!=SCHEMA or descriptor['artifact']!=ref['artifact'] or descriptor['parts']!=ref['parts']:
        raise ValueError('Provider descriptor differs from saved final')
    (output/'DESCRIPTOR.json').write_bytes(raw.getvalue())
    proof=read_and_extract(descriptor,api,boundary,output/'SCIENTIFIC_METADATA',admission)
    result=dict(status='DATA192_SAVED_DATA_RECOVERED_FULL_READBACK_NO_VM',artifact=ref,admission=admission,
                full_readback=proof,release=released,VM_calls=0,provider_writes=0,
                original_controller_failure_preserved=True,scientific_metadata=str(output/'SCIENTIFIC_METADATA'))
    save(output/'RESULT.json',result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--binding',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();print(json.dumps(recover(a.binding,a.output)))
