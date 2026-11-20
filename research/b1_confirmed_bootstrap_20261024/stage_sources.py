"""Repackage exact source017 with explicit prospective overlays; no publication."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import tarfile

ROOT=Path(__file__).resolve().parents[2]
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def stage(destination):
    destination=Path(destination).resolve();destination.relative_to(ROOT)
    prior=ROOT/'reports/b1_formal30_20261024/source017'
    packet=prior/'SOURCE_PACKET.tar';index_path=prior/'SOURCE_INDEX.json'
    if sha(packet)!='9b77a6ced6642e974506d18ed635d99b55094ca98031a1b732cdbd732ca407fd':
        raise ValueError('Exact original source017 required')
    if sha(index_path)!='b3d30f2859c90163e796c07da0bc6ce0d147479902bf90ed90081d9dc8b8022e':
        raise ValueError('Exact original source017 index required')
    index=json.loads(index_path.read_bytes())
    destination.mkdir(parents=True,exist_ok=False);package=destination/'package';package.mkdir()
    with tarfile.open(packet) as tf:
        members=tf.getmembers()
        if len(members)!=len(index['sources']) or {m.name for m in members}!=set(index['sources']):
            raise ValueError('Original packet membership differs')
        for member in members:
            target=(package/member.name).resolve();target.relative_to(package)
            if not member.isfile():raise ValueError('Regular source files only')
            data=tf.extractfile(member).read();row=index['sources'][member.name]
            if len(data)!=row['size_bytes'] or hashlib.sha256(data).hexdigest()!=row['sha256']:
                raise ValueError('Original source member differs')
            target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
    overlays={f'research/b1_formal30_20261024/{name}.py':Path(__file__).parent/(name+'.py')
              for name in ('cold_start','cloud_entry','runtime','deployment','job_launcher')}
    overlays['research/b1_range_restore_20261024.py']=ROOT/'research/b1_range_restore_20261024.py'
    for relative,source in overlays.items():
        target=package/relative;target.write_bytes(source.read_bytes())
        index['sources'][relative]=dict(source=source.relative_to(ROOT).as_posix(),sha256=sha(target),size_bytes=target.stat().st_size)
        index['b1_integration_source_sha256'][relative]=sha(target)
    index['successor_revision']=dict(task_id='B1-CONFIRMED-BOOTSTRAP-20261024',
        prior_packet_sha256=sha(packet),prior_index_sha256=sha(index_path),overlays=list(overlays),
        original_run_reopened=False,allocation_admitted=False)
    code="import sys,json,pathlib;sys.path.insert(0,sys.argv[1]);from research.b1_formal30_20261024 import cold_start,cloud_entry,runtime,deployment,job_launcher;from research import b1_range_restore_20261024;assert cloud_entry.TASK=='B1-CONFIRMED-BOOTSTRAP-20261024';d=json.loads(pathlib.Path(sys.argv[2]).read_text());runtime.verify_integration_sources(sys.argv[1],{'assets':[dict(relative_path=k,sha256=v['sha256']) for k,v in d['sources'].items()],'runtime':{'b1_integration_source_sha256':d['b1_integration_source_sha256']}});print('SUCCESSOR_COLD_IMPORT_PASS')"
    new_index=destination/'SOURCE_INDEX.json';new_index.write_text(json.dumps(index,indent=2)+'\n')
    result=subprocess.run([sys.executable,'-I','-B','-c',code,str(package),str(new_index)],cwd=package,capture_output=True,text=True)
    if result.returncode:raise RuntimeError('Successor cold import failed: '+result.stderr[-2000:])
    archive=destination/'SOURCE_PACKET.tar'
    with tarfile.open(archive,'x') as tf:
        for relative in sorted(index['sources']):tf.add(package/relative,arcname=relative,recursive=False)
    receipt=dict(status='SUCCESSOR_SOURCE_COLD_IMPORT_VERIFIED_NOT_ADMITTED',members=len(index['sources']),
        bytes=archive.stat().st_size,sha256=sha(archive),source_index_sha256=sha(new_index),
        original_packet_unchanged=sha(packet)==index['successor_revision']['prior_packet_sha256'],
        model_calls=0,cloud_calls=0)
    (destination/'PREPARED.json').write_text(json.dumps(receipt,indent=2)+'\n');return receipt

if __name__=='__main__':
    print(json.dumps(stage(sys.argv[1])))
