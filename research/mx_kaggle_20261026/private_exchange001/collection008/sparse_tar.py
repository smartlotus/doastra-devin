"""Read verified final-part objects on demand; never claim complete TAR acceptance."""
from collections import OrderedDict
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import tarfile

PART=64*1024**2
PARENT='1iR13YCRiZvHKdyEZzdFmTC0pwkWOGKHI'
ENDPOINT='lotus30/mx-original500-24-launch008@0a3bd903377247abb1376a0ea8309f4e'
CONTRACT='f6060a1f5ef8c8e87cf36fa34712eb8b056b46e076af1040ef779dcab1cc17dd'
LABEL='MX-FORMAL-f6060a1f5ef8-FINAL-part-'

class PrefixEnd(EOFError):pass

def parts_from_listing(listing):
    if listing.get('complete') is not True:raise ValueError('Complete root listing required')
    rows={}
    for row in listing['files']:
        name=row['name']
        if not name.startswith(LABEL):continue
        match=re.fullmatch(re.escape(LABEL)+r'(\d{4})-([0-9a-f]{64})',name)
        if not match:raise ValueError('Malformed final part name')
        index=int(match[1]);props=row.get('appProperties',{})
        if (index in rows or PARENT not in row.get('parents',[])
            or props.get('doastra_line')!='mx01' or props.get('sha256')!=match[2]
            or not 0<int(row['size'])<=PART):raise ValueError('Duplicate/foreign/invalid part')
        rows[index]=dict(index=index,file_id=row['id'],bytes=int(row['size']),sha256=match[2],
                         createdTime=row.get('createdTime'),name=name)
    if not rows or sorted(rows)!=list(range(1,len(rows)+1)):raise ValueError('Contiguous prefix required')
    ordered=[rows[i] for i in sorted(rows)]
    if any(row['bytes']!=PART for row in ordered[:-1]):raise ValueError('Short interior part')
    return ordered

class VerifiedParts(io.RawIOBase):
    """fetch(row,sink) must perform original API.verify_bytes; double-check locally.

    No sessions, credentials or provider writes are created by this module.
    Cache holds at most two full parts; read() refuses unexpectedly large copies.
    """
    def __init__(self,rows,fetch,*,part_bytes=PART):
        self.rows=rows;self.fetch=fetch;self.part_bytes=part_bytes
        self.length=sum(r['bytes'] for r in rows);self.position=0
        self.cache=OrderedDict();self.verified={};self.peak_cache_parts=0
    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.position
    def seek(self,offset,whence=0):
        position=offset if whence==0 else self.position+offset if whence==1 else self.length+offset if whence==2 else -1
        if position<0:raise ValueError('Invalid seek')
        self.position=position;return position
    def _part(self,index):
        if index>=len(self.rows):raise PrefixEnd('Original published prefix ends before requested member')
        if index in self.cache:self.cache.move_to_end(index);return self.cache[index]
        # Evict before fetching so even the temporary transfer buffer fits two parts.
        while len(self.cache)>=2:self.cache.popitem(last=False)
        row=self.rows[index];sink=io.BytesIO()
        count=self.fetch(row,sink);raw=sink.getvalue()
        if count!=row['bytes'] or len(raw)!=row['bytes'] or hashlib.sha256(raw).hexdigest()!=row['sha256']:
            raise ValueError('Full published part bytes/hash differ')
        self.cache[index]=raw;self.verified[index+1]=row
        self.peak_cache_parts=max(self.peak_cache_parts,len(self.cache))
        return raw
    def read(self,size=-1):
        if size<0 or size>16*1024**2:raise ValueError('Bounded metadata reads only')
        if size==0:return b''
        if self.position+size>self.length:raise PrefixEnd('Missing original TAR tail')
        chunks=[];left=size
        while left:
            index,offset=divmod(self.position,self.part_bytes);raw=self._part(index)
            count=min(left,len(raw)-offset)
            if count<=0:raise PrefixEnd('Missing part bytes')
            chunks.append(raw[offset:offset+count]);self.position+=count;left-=count
        return b''.join(chunks)

def extract_metadata(listing_path,output,fetch,*,max_member_bytes=8*1024**2,max_total_bytes=64*1024**2):
    """Root calls after reviewing actual listing; first identity binds evidence.

    Traverses TAR headers by seek, skipping tensor payloads. Stops before first
    C1 tensor because C1 FINAL/STATUS/all STEP/CALLS precede it in frozen order.
    Output is forensic partial evidence, never a restored run or full archive.
    """
    listing_path=Path(listing_path);raw_listing=listing_path.read_bytes()
    rows=parts_from_listing(json.loads(raw_listing));output=Path(output).resolve()
    root=Path(__file__).resolve().parents[4];output.relative_to(root)
    output.mkdir(parents=True,exist_ok=False)
    stream=VerifiedParts(rows,fetch);seen=set();saved={};total=0;identity=None
    stop='UNKNOWN';last=None
    try:
        with tarfile.open(fileobj=stream,mode='r:') as archive:
            while True:
                member=archive.next()
                if member is None:stop='TAR_END_OBSERVED_WITHOUT_DESCRIPTOR';break
                last=dict(name=member.name,header_offset=member.offset,data_offset=member.offset_data,bytes=member.size)
                path=PurePosixPath(member.name)
                if (member.name in seen or not member.isfile() or path.is_absolute() or '..' in path.parts
                    or '\\' in member.name or ':' in member.name or not path.parts or path.parts[0]!='run'
                    or 'private' in path.parts):raise ValueError('Unsafe or duplicate original member')
                seen.add(member.name)
                if member.name=='run/training/C1/step0025.pt':
                    stop='STOPPED_BEFORE_C1_TENSORS_METADATA_PREFIX_ONLY';break
                if path.suffix.lower() not in ('.json','.jsonl','.csv','.npz') or member.size>max_member_bytes:continue
                if total+member.size>max_total_bytes:raise ValueError('Bounded metadata output exceeded')
                body=archive.extractfile(member).read()
                if len(body)!=member.size:raise ValueError('Incomplete metadata member')
                if member.name=='run/IDENTITY.json':
                    identity=json.loads(body)
                    if identity.get('endpoint')!=ENDPOINT or identity.get('contract_sha256')!=CONTRACT:
                        raise ValueError('Foreign run identity; labels alone are insufficient')
                if identity is None:raise ValueError('Expected original identity before metadata extraction')
                target=output/'evidence'/Path(*path.parts);target.parent.mkdir(parents=True,exist_ok=True)
                with target.open('xb') as out:out.write(body)
                saved[member.name]=dict(bytes=len(body),sha256=hashlib.sha256(body).hexdigest(),
                    header_offset=member.offset,data_offset=member.offset_data)
                total+=len(body)
    except PrefixEnd:
        stop='PUBLISHED_PREFIX_END_MISSING_TAIL'
    finally:
        receipt=dict(status='PARTIAL_FORENSIC_METADATA_NOT_FULL_ARCHIVE_ACCEPTANCE',
            stop=stop,identity=identity,listing_sha256=hashlib.sha256(raw_listing).hexdigest(),
            descriptor_available=False,whole_archive_sha_verified=False,scientific_acceptance=False,
            listed_part_count=len(rows),verified_parts=list(stream.verified.values()),
            peak_cached_parts=stream.peak_cache_parts,extracted_bytes=total,members=saved,last_header=last,
            provenance_limit='Identity binds first-part run; separate listed parts lack original descriptor chain. Each fetched full part hash is verified; cross-part run provenance also requires scientific receipt consistency.')
        with (output/'PARTIAL_READBACK.json').open('x',encoding='utf8') as out:json.dump(receipt,out,indent=2);out.write('\n')
    return receipt
