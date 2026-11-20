"""Lossless small Contents uploads of the frozen scientific source TAR."""
from pathlib import Path
import gzip,hashlib,json,os

LIMIT=32768

def digest(raw):return hashlib.sha256(raw).hexdigest()

def prepare(source,directory):
    source=Path(source);directory=Path(directory);directory.mkdir(exist_ok=False)
    raw=source.read_bytes()
    if not 0<len(raw)<=32*1024*1024:raise ValueError('Bounded frozen source packet required')
    packed=gzip.compress(raw,compresslevel=6,mtime=0);parts=[]
    for index,offset in enumerate(range(0,len(packed),LIMIT)):
        block=packed[offset:offset+LIMIT];name='SOURCE_PACKET.gz.part'+str(index).zfill(3)
        (directory/name).write_bytes(block)
        parts.append(dict(index=index,name=name,offset=offset,bytes=len(block),sha256=digest(block)))
    value=dict(schema='data192.bootstrap.gzip32k.v1',raw_bytes=len(raw),raw_sha256=digest(raw),
               gzip_bytes=len(packed),gzip_sha256=digest(packed),parts=parts)
    path=directory/'SOURCE_PACKET_UPLOAD.json';path.write_text(json.dumps(value,indent=2),encoding='utf8')
    return value

def materialize(base):
    base=Path(base);value=json.loads((base/'SOURCE_PACKET_UPLOAD.json').read_bytes())
    if value['schema']!='data192.bootstrap.gzip32k.v1' or not 0<value['raw_bytes']<=32*1024*1024:
        raise ValueError('Frozen bootstrap schema/size differs')
    with (base/'PACKET_REASSEMBLY.claim').open('x') as f:f.write('one materialization; never redispatch')
    blocks=[];offset=0
    for index,part in enumerate(value['parts']):
        name='SOURCE_PACKET.gz.part'+str(index).zfill(3)
        if part['index']!=index or part['offset']!=offset or part['name']!=name or not 0<part['bytes']<=LIMIT:
            raise ValueError('Bootstrap part order/size differs')
        block=(base/name).read_bytes()
        if len(block)!=part['bytes'] or digest(block)!=part['sha256']:raise ValueError('Bootstrap part bytes differ')
        blocks.append(block);offset+=len(block)
    packed=b''.join(blocks)
    if len(packed)!=value['gzip_bytes'] or digest(packed)!=value['gzip_sha256']:raise ValueError('Gzip whole identity differs')
    raw=gzip.decompress(packed)
    if len(raw)!=value['raw_bytes'] or digest(raw)!=value['raw_sha256']:raise ValueError('Original TAR bytes differ')
    with (base/'SOURCE_PACKET.tar').open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    receipt=dict(status='ORIGINAL_SOURCE_TAR_REASSEMBLED',bytes=len(raw),sha256=digest(raw),parts=len(blocks))
    with (base/'PACKET_REASSEMBLED.json').open('x',encoding='utf8') as f:
        json.dump(receipt,f,indent=2);f.flush();os.fsync(f.fileno())
    return receipt
