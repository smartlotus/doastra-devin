"""Bounded official Ubuntu DEB retrieval and target-only byte comparison."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile
import urllib.request
import urllib.parse
import zstandard

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'.runtime/can_kaggle_20261026/library_source008'
REPORT=ROOT/'reports/can_kaggle_20261026/library_source008'
TARGETS={'libz.so.1.3':(113000,'86200da370f20476a2507e9097a789b5ef97269b4ca8d5e164ad82dab9d99892'),
         'liblzma.so.5.4.5':(202904,'696e868dd0700a19a6d65fc01608ec2d70d3cb91f65710e89180cd2e688f30cb')}
def sha(raw):return hashlib.sha256(raw).hexdigest()
def ar(raw):
    if raw[:8]!=b'!<arch>\n':raise ValueError('Not DEB')
    n=8
    while n<len(raw):
        header=raw[n:n+60];size=int(header[48:58]);n+=60
        yield header[:16].decode().strip().rstrip('/'),raw[n:n+size]
        n+=size+size%2
def main():
    p=argparse.ArgumentParser();p.add_argument('url');a=p.parse_args()
    url=urllib.parse.urlparse(a.url)
    if url.scheme!='https' or url.hostname not in ('archive.ubuntu.com','security.ubuntu.com','snapshot.ubuntu.com','launchpad.net','launchpadlibrarian.net'):
        raise ValueError('Official HTTPS Ubuntu source required')
    name=Path(urllib.parse.unquote(url.path)).name
    if not name.endswith('_amd64.deb') or not name.startswith(('zlib1g_','liblzma5_')):raise ValueError('Exact candidate package family required')
    BASE.mkdir(parents=True,exist_ok=True);REPORT.mkdir(parents=True,exist_ok=True)
    report=REPORT/(name+'.json');target=BASE/name
    if not report.exists() and len([r for r in REPORT.glob('*.deb.json')])>=6:
        raise ValueError('Six distinct candidate cap')
    if report.exists():
        if target.exists():raise ValueError('Preserve existing downloaded candidate')
        report=REPORT/(name+'.attempt2.json')
        if report.exists():raise ValueError('Two transport attempts exhausted')
    if len(list(BASE.glob('*.deb')))>=6:raise ValueError('Six-package cap')
    used=sum(x.stat().st_size for x in BASE.glob('*.deb'));remaining=15*1024**2-used
    result=dict(url=a.url,filename=name,status='INTENT')
    report.write_text(json.dumps(result))
    try:
        with urllib.request.urlopen(a.url,timeout=45) as response:
            actual=urllib.parse.urlparse(response.url)
            if actual.scheme!='https' or actual.hostname not in ('archive.ubuntu.com','security.ubuntu.com','snapshot.ubuntu.com','launchpad.net','launchpadlibrarian.net'):raise ValueError('Unofficial redirect')
            raw=response.read(min(remaining,2*1024**2)+1)
            if len(raw)>min(remaining,2*1024**2):raise ValueError('Byte budget exceeded')
            result['final_url']=response.url
        with target.open('xb') as f:f.write(raw)
        result.update(package_bytes=len(raw),package_sha256=sha(raw),libraries=[])
        for part,data in ar(raw):
            if not part.startswith(('data.tar','control.tar')):continue
            if part.endswith('.zst'):data=zstandard.ZstdDecompressor().decompress(data,max_output_size=4*1024**2)
            with tarfile.open(fileobj=io.BytesIO(data)) as t:
                if part.startswith('control'):
                    member=next(m for m in t.getmembers() if m.name.lstrip('./')=='control')
                    text=t.extractfile(member).read().decode()
                    result['control']={l.split(': ',1)[0]:l.split(': ',1)[1] for l in text.splitlines() if ': ' in l and l.split(': ',1)[0] in ('Package','Version','Architecture','Source')}
                else:
                    for member in t.getmembers():
                        basename=Path(member.name).name
                        if basename not in TARGETS:continue
                        if not member.isfile() or member.size>1024**2:raise ValueError('Unsafe target member')
                        content=t.extractfile(member).read();expected_size,expected_sha=TARGETS[basename]
                        destination=BASE/(name+'.extracted')/basename;destination.parent.mkdir(exist_ok=True)
                        with destination.open('xb') as f:f.write(content)
                        result['libraries'].append(dict(member=member.name,bytes=len(content),sha256=sha(content),
                            match=len(content)==expected_size and sha(content)==expected_sha,path=str(destination.relative_to(ROOT))))
        result['status']='EXACT_MATCH' if any(v['match'] for v in result['libraries']) else 'MISMATCH_RETAINED'
    except Exception as error:
        result.update(status='FAILED_RETAINED',error_type=type(error).__name__,error=str(error))
    report.write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
