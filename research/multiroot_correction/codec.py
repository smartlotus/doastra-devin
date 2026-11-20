"""One run-local full anchor and direct lossless native byte deltas."""
from pathlib import Path
import hashlib,json,re,zlib,zipfile
import numpy as np
from research.skill_recovery import common

VERSION='native-direct-xor-zlib-v1'
MAX_NATIVE=64*1024*1024
_cache={}

def sha(raw):return hashlib.sha256(raw).hexdigest()

def _spec(c):
    s=c['storage']
    if s['codec']!=VERSION or s['max_native_bytes']!=MAX_NATIVE or not re.fullmatch('[0-9a-f]{64}',s['anchor_native_sha256']):
        raise ValueError('invalid native storage specification')
    if type(s['anchor_length']) is not int or not 0<s['anchor_length']<=MAX_NATIVE:raise ValueError('anchor length outside buffer bound')
    source=Path(s['anchor_source_npz'])
    if source.is_absolute() or '..' in source.parts or source.as_posix()!=s['anchor_source_npz']:
        raise ValueError('anchor source must be an explicit project-relative binding')
    if c.get('inputs',{}).get(source.as_posix())!=s['anchor_source_npz_sha256']:
        raise ValueError('anchor source is not bound by this contract')
    return s

def _paths(run,c):
    s=_spec(c);folder=Path(run)/'native_anchor'
    if folder.is_symlink() or folder.resolve()!=Path(run).resolve()/'native_anchor':raise ValueError('external native anchor path')
    stem=folder/s['anchor_native_sha256'];return stem.with_suffix('.npz'),stem.with_suffix('.json')

def _read_npz(path,length):
    # Reject malicious shape/zip expansion before numpy allocates the payload.
    if path.stat().st_size>MAX_NATIVE+1024*1024:raise ValueError('oversized native anchor')
    with zipfile.ZipFile(path) as z:
        if z.namelist()!=['native.npy'] or z.getinfo('native.npy').file_size>MAX_NATIVE+1024:raise ValueError('invalid anchor archive')
        with z.open('native.npy') as f:
            v=np.lib.format.read_magic(f)
            shape,order,dtype=(np.lib.format.read_array_header_1_0(f) if v==(1,0) else np.lib.format.read_array_header_2_0(f))
        if shape!=(length,) or order or dtype!=np.dtype('uint8'):raise ValueError('anchor shape/dtype mismatch')
    with np.load(path,allow_pickle=False) as a:return a['native'].tobytes()

def anchor(run,c,*,create=False,force=False):
    s=_spec(c);path,receipt=_paths(run,c)
    if path.is_symlink() or receipt.is_symlink():raise ValueError('external native anchor')
    if not receipt.exists():
        if not create:raise ValueError('native anchor receipt missing')
        source=common.ROOT/s['anchor_source_npz']
        if common.sha256_file(source)!=s['anchor_source_npz_sha256']:raise ValueError('bound anchor source changed')
        with np.load(source,allow_pickle=False) as a:raw=a['native_data_bytes'].tobytes()
        if len(raw)!=s['anchor_length'] or sha(raw)!=s['anchor_native_sha256']:raise ValueError('anchor source bytes changed')
        if path.exists():
            if _read_npz(path,len(raw))!=raw:raise ValueError('uncommitted anchor has different content')
        else:common.atomic_npz(path,native=np.frombuffer(raw,np.uint8))
        # Publication order is full verified bytes, then receipt, then any packet.
        if _read_npz(path,len(raw))!=raw:raise ValueError('anchor write verification failed')
        common.write_json(receipt,dict(codec=VERSION,native_sha256=sha(raw),length=len(raw),file_sha256=common.sha256_file(path)))
    if not path.exists() or receipt.stat().st_size>4096:raise ValueError('native anchor absent/invalid')
    row=common.read_json(receipt)
    expected=dict(codec=VERSION,native_sha256=s['anchor_native_sha256'],length=s['anchor_length'])
    if any(row.get(k)!=v for k,v in expected.items()):raise ValueError('native anchor receipt differs')
    key=(str(path.resolve()),path.stat().st_size,path.stat().st_mtime_ns,receipt.stat().st_mtime_ns,row.get('file_sha256'))
    if not force and key in _cache:return _cache[key]
    if common.sha256_file(path)!=row['file_sha256']:raise ValueError('native anchor file checksum differs')
    raw=_read_npz(path,s['anchor_length'])
    if sha(raw)!=s['anchor_native_sha256']:raise ValueError('native anchor SHA differs')
    _cache.clear();_cache[key]=raw;return raw

def metadata(arrays,c):
    s=_spec(c)
    if 'native_data_bytes' in arrays:raise ValueError('ambiguous full/delta native packet')
    text=arrays['native_codec_json']
    if text.shape!=() or text.dtype.kind!='U' or text.nbytes>8192:raise ValueError('invalid codec metadata scalar')
    m=json.loads(str(text.item()));n=m.get('length');z=arrays['native_delta_z']
    if (m.get('codec')!=VERSION or m.get('anchor_sha256')!=s['anchor_native_sha256']
        or type(n) is not int or not 0<n<=MAX_NATIVE or z.dtype!=np.uint8 or z.ndim!=1 or not 1<=len(z)<=MAX_NATIVE+1024*1024
        or not re.fullmatch('[0-9a-f]{64}',str(m.get('native_sha256')))
        or sha(z.tobytes())!=m.get('delta_sha256')):raise ValueError('native delta version/length/hash differs')
    return m

def pack(run,c,arrays):
    if 'storage' not in c:return arrays  # Legacy isolated fixtures only; V2 always binds storage.
    a=dict(arrays);raw_array=a.pop('native_data_bytes')
    if raw_array.dtype!=np.uint8 or raw_array.ndim!=1 or not 0<len(raw_array)<=MAX_NATIVE:raise ValueError('native bytes exceed legal buffer')
    raw=raw_array.tobytes();base=anchor(run,c);delta=raw_array.copy();n=min(len(delta),len(base))
    np.bitwise_xor(delta[:n],np.frombuffer(base,np.uint8)[:n],out=delta[:n])
    packed=zlib.compress(delta);m=dict(codec=VERSION,anchor_sha256=c['storage']['anchor_native_sha256'],length=len(raw),
        native_sha256=sha(raw),delta_sha256=sha(packed))
    a.update(native_codec_json=np.asarray(json.dumps(m,sort_keys=True)),native_delta_z=np.frombuffer(packed,np.uint8).copy())
    return a

def unpack(run,c,arrays):
    if 'native_codec_json' not in arrays:
        if 'storage' in c:raise ValueError('V2 END packet requires its native codec')
        return arrays
    m=metadata(arrays,c);base=anchor(run,c);z=arrays['native_delta_z'].tobytes()
    d=zlib.decompressobj();raw=d.decompress(z,m['length']+1)
    if len(raw)!=m['length'] or not d.eof or d.unused_data or d.unconsumed_tail:raise ValueError('native delta truncated/oversized/trailing stream')
    out=np.frombuffer(raw,np.uint8).copy();n=min(len(out),len(base))
    np.bitwise_xor(out[:n],np.frombuffer(base,np.uint8)[:n],out=out[:n])
    if sha(out.tobytes())!=m['native_sha256']:raise ValueError('reconstructed native SHA differs')
    return {**{k:v for k,v in arrays.items() if k not in ('native_codec_json','native_delta_z')},'native_data_bytes':out}

def verify(run,c,arrays):
    """Receipt audit after commit: immutable anchor plus encoded payload integrity."""
    metadata(arrays,c);anchor(run,c)

def commit(run,c,stage,key,row,arrays):
    old=common.episode_unit(run,stage,key)
    if old:
        if old[0]!=row or set(old[1])!=set(arrays) or any(not np.array_equal(old[1][k],v) for k,v in arrays.items()):
            raise ValueError('different contents for committed native packet')
        return old
    common.episode_unit(run,stage,key,row=row,arrays=arrays)
    return row,arrays
