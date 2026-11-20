"""Fixed96 CPU numeric projection from a caller-supplied original tar or stdin.

No network, credentials, native simulation, model, or new data collection.
Full original tar SHA is verified before a projection can be committed.
"""
import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import tarfile
import zipfile
import numpy as np

HERE=Path(__file__).resolve().parent
INDEX_SHA='899dc3afd6cc204875abe1cf4ac62670323fa053feb565f865e3f824bf9c73af'
MIB=1024**2
CAPTURE_CAPS={'ARTIFACT_MANIFEST.json':4*MIB,'UNIT_RESULT.json':MIB,'meta':8*MIB,'npz':8*MIB}

def require(condition,message):
    if not condition:raise ValueError(message)

def canonical(v):
    return json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)

def sha(v):return hashlib.sha256(v).hexdigest()

def load_index():
    raw=(HERE/'SOURCE_INDEX.json').read_bytes()
    require(sha(raw)==INDEX_SHA,'Fixed96 source index changed')
    v=json.loads(raw)
    require(len(v['episodes'])==96 and len({x['root'] for x in v['episodes']})==96,'Fixed96 identity count')
    return v

class DigestReader:
    def __init__(self,stream,limit):
        self.stream=stream;self.limit=limit;self.count=0;self.digest=hashlib.sha256()
    def read(self,n=-1):
        # Never request an unbounded read, even during tar trailing-byte drain.
        n=min(MIB,n) if n>=0 else MIB
        b=self.stream.read(n)
        self.count+=len(b)
        require(self.count<=self.limit,'Input exceeds exact frozen tar byte count')
        self.digest.update(b)
        return b

def decode(node,arrays,budget):
    budget[0]+=1
    require(budget[0]<=100000,'Packet tree node cap')
    kind=node['kind']
    if kind=='scalar':return node['value']
    if kind=='array':return arrays[node['key']]
    if kind=='dict':return {k:decode(v,arrays,budget) for k,v in node['items'].items()}
    if kind in ('tuple','list'):return [decode(v,arrays,budget) for v in node['items']]
    # Original numeric expert trajectories do not require bytes/tensor/deque.
    raise ValueError('Unexpected expert packet kind:'+str(kind))

def packet(meta_raw,npz_raw):
    meta=json.loads(meta_raw)
    require(meta['schema']=='matched-labeler-packet-v1','Packet schema')
    require(sha(npz_raw)==meta['archive_sha256'],'Packet NPZ SHA')
    require(0<meta['array_count']<=6000 and meta['logical_array_bytes']<=16*MIB,'Packet logical array cap')
    with zipfile.ZipFile(io.BytesIO(npz_raw)) as z:
        infos=z.infolist()
        require(len(infos)==meta['array_count'] and len({i.filename for i in infos})==len(infos),'NPZ member inventory')
        require(sum(i.file_size for i in infos)<=18*MIB,'NPZ uncompressed byte cap')
        require(all(i.filename.endswith('.npy') and i.compress_type in (zipfile.ZIP_STORED,zipfile.ZIP_DEFLATED)
                    and not i.flag_bits&1 for i in infos),'NPZ compression/type')
    with np.load(io.BytesIO(npz_raw),allow_pickle=False) as z:
        arrays={k:z[k] for k in z.files}
    require(len(arrays)==meta['array_count'] and all(not x.dtype.hasobject for x in arrays.values()),'Numeric arrays only')
    require(sum(x.nbytes for x in arrays.values())==meta['logical_array_bytes'],'Logical array bytes')
    h=hashlib.sha256(canonical(meta['tree']).encode())
    for key in sorted(arrays,key=int):
        v=np.ascontiguousarray(arrays[key])
        h.update(canonical(dict(key=key,dtype=v.dtype.str,shape=list(v.shape))).encode())
        h.update(v.tobytes())
    require(h.hexdigest()==meta['fingerprint'],'Packet tree/array fingerprint')
    return decode(meta['tree'],arrays,[0]),meta['fingerprint']

def extract_stream(stream,record):
    stem=record['stem'];required=['ARTIFACT_MANIFEST.json','UNIT_RESULT.json',stem+'_trajectory.json',stem+'_trajectory.npz']
    reader=DigestReader(stream,record['raw']['bytes']);kept={};seen=set()
    # r| handles the evidenced uncompressed tar, never gzip guessing or disk extraction.
    with tarfile.open(fileobj=reader,mode='r|') as tar:
        for member in tar:
            p=PurePosixPath(member.name)
            require(member.isfile() and not p.is_absolute() and '..' not in p.parts
                    and '\\' not in member.name and ':' not in member.name,'Unsafe/non-file tar member')
            require(member.name not in seen and len(seen)<50000,'Duplicate/member count cap')
            seen.add(member.name)
            if member.name not in required:continue
            cap=CAPTURE_CAPS.get(member.name,CAPTURE_CAPS['meta' if member.name.endswith('.json') else 'npz'])
            require(0<=member.size<=cap,'Required member buffer cap')
            kept[member.name]=tar.extractfile(member).read(cap+1)
            require(len(kept[member.name])==member.size,'Short required member')
    # Include tar padding/trailing bytes in the original whole-object SHA.
    while reader.read(MIB):pass
    require(reader.count==record['raw']['bytes'],'Incomplete original tar bytes')
    require(reader.digest.hexdigest()==record['raw']['sha256'],'Original whole-tar SHA mismatch')
    require(set(kept)==set(required),'Required original geometry members absent')
    inventory=json.loads(kept['ARTIFACT_MANIFEST.json']);by={x['path']:x for x in inventory}
    require(len(by)==len(inventory) and set(by)|{'ARTIFACT_MANIFEST.json'}==seen,'Artifact member inventory')
    member_refs=[]
    for name in required:
        raw=kept[name];member_refs.append(dict(path=name,bytes=len(raw),sha256=sha(raw)))
        if name!='ARTIFACT_MANIFEST.json':
            require(by[name]['bytes']==len(raw) and by[name]['sha256']==sha(raw),'Embedded artifact manifest binding')
    row=json.loads(kept['UNIT_RESULT.json'])
    for k in ('root','condition','source_contract','steps','first_hit','initial_fingerprint','stem'):
        require(row[k]==record[k],'Original UNIT_RESULT identity differs:'+k)
    require(row['status']=='QUALIFIED' and row['label_qualified'] and row['held_controls']==10,'Qualified selected demonstration')
    trace,fingerprint=packet(kept[stem+'_trajectory.json'],kept[stem+'_trajectory.npz'])
    states=trace['states'];actions=np.asarray(trace['actions'],dtype=np.float32);n=record['steps']
    require(0<n<=360 and len(states)==n+1 and actions.shape==(n,2) and np.isfinite(actions).all(),'Fixed selected episode lengths')
    values=[];hits=[]
    for t,s in enumerate(states):
        vectors={k:np.asarray(s[k],dtype=float) for k in ('block_xy','target_xy','ee_xy','mocap_xy','joint_state')}
        require(all(v.shape==((5,) if k=='joint_state' else (2,)) and np.isfinite(v).all() for k,v in vectors.items()),'Finite evidenced geometry fields')
        b,g,e,mc,q=[vectors[k] for k in ('block_xy','target_xy','ee_xy','mocap_xy','joint_state')]
        angle=math.atan2(math.sin(s['block_yaw']-s['target_yaw']),math.cos(s['block_yaw']-s['target_yaw']))
        dist=float(np.linalg.norm(b-g));yaw=abs(math.degrees(angle))
        require(math.isclose(dist,s['dxy'],abs_tol=1e-12) and math.isclose(yaw,s['yaw_error_deg'],abs_tol=1e-10),'Reconstructed task geometry')
        if t:
            require(np.array_equal(mc,actions[t-1].astype(float)),'Action/next-mocap alignment')
            require(math.isclose(s['time']-states[t-1]['time'],.1,abs_tol=1e-10),'Control time alignment')
        hits.append(dist<=.015 and yaw<=5)
        values.append(dict(t=t,time=float(s['time']),block_xy=b.tolist(),target_xy=g.tolist(),
            block_yaw=float(s['block_yaw']),target_yaw=float(s['target_yaw']),block_z=float(s['block_z']),ee_xy=e.tolist(),
            mocap_xy=mc.tolist(),joint_state=q.tolist(),block_minus_target_xy=(b-g).tolist(),
            wrapped_yaw_error_rad=angle,ee_minus_block_xy=(e-b).tolist(),
            mocap_minus_ee_xy=(mc-e).tolist()))
    first=next((i for i,hit in enumerate(hits) if hit),None)
    require(first==record['first_hit'] and first+10==n and not hits[0] and all(hits[first:]),'Original first-hit/10-control hold')
    return dict(schema='doastra.act.expert-numeric-projection.v1',status='VERIFIED_ORIGINAL_NUMERIC_PROJECTION',
        root=record['root'],condition=record['condition'],source_contract=record['source_contract'],
        base24=record.get('base24'),source_index_sha256=INDEX_SHA,original_tar={k:record['raw'][k] for k in ('bytes','sha256')},
        member_refs=member_refs,packet_fingerprint=fingerprint,steps=n,first_hit=first,
        source_is_training_expert=True,states=values,actions_xy=actions.tolist(),
        new_native_calls=0,new_model_calls=0,new_training_updates=0)

def commit(value):
    out=HERE/'projections';out.mkdir(exist_ok=True)
    raw=(json.dumps(value,separators=(',',':'),allow_nan=False)+'\n').encode()
    require(len(raw)<=2*MIB,'Episode output cap')
    require(sum(p.stat().st_size for p in out.iterdir() if p.is_file())+len(raw)<=16*MIB,'Fixed96 total output cap')
    require(shutil.disk_usage(out).free>=len(raw)+64*MIB,'Local projection disk reserve')
    target=out/(str(value['root'])+'.json');pending=target.with_suffix('.pending')
    require(not target.exists() and not pending.exists(),'Existing projection/pending preserved; inspect before retry')
    with pending.open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    # Hard-link commit refuses an existing target on both Windows and Linux.
    os.link(pending,target);pending.unlink()
    return dict(path=str(target),bytes=len(raw),sha256=sha(raw),root=value['root'])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=int,required=True)
    p.add_argument('--input',required=True,help='Original uncompressed tar path or - for binary stdin')
    a=p.parse_args();index=load_index();matches=[x for x in index['episodes'] if x['root']==a.root]
    require(len(matches)==1,'Root outside fixed selected96; no qualification/holdout/replacement accepted')
    require(not (HERE/'projections'/(str(a.root)+'.json')).exists(),'Projection already committed; do not re-fetch')
    if a.input=='-':value=extract_stream(sys.stdin.buffer,matches[0])
    else:
        with Path(a.input).open('rb') as stream:value=extract_stream(stream,matches[0])
    print(json.dumps(dict(status='PASS_VERIFIED_FIXED96_MEMBER',output=commit(value))))

if __name__=='__main__':main()
