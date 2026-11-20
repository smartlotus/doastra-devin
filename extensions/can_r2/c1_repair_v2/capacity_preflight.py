"""Read official wheel ZIP central directories without downloading/installing payloads."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import io
import json
import struct
import urllib.request
import zipfile

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'reports/branch3_can_r2_20261020/c1_repair_v2'
LOCK=ROOT/'reports/branch3_can_r2_20261020/c1_prepare_v1/INSTALLED_LOCK_RESULT.json'


def get(url,headers=None,limit=4*1024**2):
    with urllib.request.urlopen(urllib.request.Request(url,headers=headers or {}),timeout=30) as r:
        data=r.read(limit+1)
        assert len(data)<=limit
        return data,dict(r.headers)


class RemoteZip(io.RawIOBase):
    def __init__(self,url,size):self.url=url;self.size=size;self.pos=0;self.received=0
    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        self.pos=offset if whence==0 else ((self.pos if whence==1 else self.size)+offset)
        assert 0<=self.pos<=self.size
        return self.pos
    def read(self,size=-1):
        size=self.size-self.pos if size<0 else min(size,self.size-self.pos)
        if not size:return b''
        assert size<4*1024**2, 'Only small ZIP metadata ranges allowed'
        start=self.pos;end=start+size-1
        data,headers=get(self.url,{'Range':f'bytes={start}-{end}'},size)
        assert headers.get('Content-Range')==f'bytes {start}-{end}/{self.size}'
        assert len(data)==size
        self.pos+=size;self.received+=size
        assert self.received<8*1024**2
        return data


def inspect(row):
    metadata,_=get('https://pypi.org/pypi/'+row['name']+'/'+row['version']+'/json')
    candidates=[x for x in json.loads(metadata)['urls'] if x['filename']==row['filename']]
    assert len(candidates)==1
    artifact=candidates[0]
    assert artifact['digests']['sha256']==row['sha256'] and artifact['size']==row['bytes']
    assert artifact['url'].startswith('https://files.pythonhosted.org/')
    remote=RemoteZip(artifact['url'],row['bytes'])
    with zipfile.ZipFile(remote) as z:
        info=z.infolist()
        assert not any(Path(x.filename).is_absolute() or '..' in Path(x.filename).parts for x in info)
    return dict(**row,official_url=artifact['url'],uncompressed_bytes=sum(x.file_size for x in info),file_count=len(info),metadata_received_bytes=remote.received)


def main():
    lock=json.loads(LOCK.read_text())
    rows=[x for x in lock['selected'] if x['name']!='evdev']
    with ThreadPoolExecutor(max_workers=4) as pool:result=list(pool.map(inspect,rows))
    wheels=sum(x['bytes'] for x in result)
    unpacked=sum(x['uncompressed_bytes'] for x in result)
    # These are hard admission allowances, not measured compression ratios.
    allowances=dict(evdev_built_wheel_and_unpacked=16*1024**2,osmesa_debs_and_extracted=256*1024**2,logs_source_inputs_build_tmp=64*1024**2)
    projected=wheels+unpacked+sum(allowances.values())
    # Package after dropping only this task's closed venv. This avoids co-resident
    # unpacked venv + archive. Preserve wheel/library/source bytes and manifests.
    post_venv_archive_bound=2*(wheels+allowances['osmesa_debs_and_extracted']+allowances['evdev_built_wheel_and_unpacked'])+allowances['logs_source_inputs_build_tmp']
    value=dict(status='STATIC_CAPACITY_POSSIBLE_WITH_RUNTIME_HARD_GUARDS',official_wheels=result,
               official_binary_wheel_bytes=wheels,zip_uncompressed_bytes=unpacked,
               allowances_bytes=allowances,peak_before_archive_bound=projected,
               peak_after_own_closed_venv_removal_and_archive_bound=post_venv_archive_bound,
               retained_cap=2*1024**3,requires_closed_venv_removed_before_archive=True,
               prior_complete_disk_breakdown='UNKNOWN_VM_RELEASED',native_calls=0,
               interpretation='Static capacity proposal. Runtime actual bytes and all allowances must pass; no archive/source/native qualification inferred.')
    assert max(projected,post_venv_archive_bound)<value['retained_cap']
    (OUT/'CAPACITY_PREFLIGHT.json').open('x',encoding='utf8').write(json.dumps(value,indent=2)+'\n')
    print(json.dumps({k:v for k,v in value.items() if k!='official_wheels'},indent=2))


if __name__=='__main__':main()
