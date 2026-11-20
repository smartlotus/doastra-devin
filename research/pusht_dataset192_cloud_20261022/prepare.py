"""Freeze exact real192 inputs and CPU-only source closure; no network/VM."""
from pathlib import Path
import argparse,hashlib,json,tarfile,io,subprocess,sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from research.pusht_dataset192_cloud_20261022.common import read,write,sha

SOURCE_FILES={
 'research/pusht_dataset192_20261022':('__init__.py','admission.py','export.py','package.py'),
 'research/pusht_round2_20261020_v1':('__init__.py','export_dataset.py','admission_audit.py','support.py'),
 'research/matched_labeler':('__init__.py','packet.py'),
 'research/standard_reset_labeler':('__init__.py','rules.py'),
 'research/pusht_pool_a160_20261021_v1':('__init__.py','common.py'),
 'research/pusht_act_pool_20261021/portable_unit':('__init__.py','manifest.py','dataset_adapter.py','recipe.py','pool_provenance.py','vendor_data.py'),
 'research/pusht_dataset192_cloud_20261022':('__init__.py','common.py','compute.py'),
}

def prepare(destination):
    destination=Path(destination).resolve();destination.relative_to(ROOT/'reports/pusht_dataset192_cloud_20261022');destination.mkdir(parents=True,exist_ok=False)
    receipt_path=ROOT/'reports/pusht_dataset192_20261022/EXPORT_INPUTS_PREPARED.json';receipt=read(receipt_path)
    inputs=Path(receipt['path']);inputs.resolve().relative_to(ROOT)
    files={}
    for item in receipt['assets']:
        p=(inputs/item['relative_path']).resolve();p.relative_to(inputs)
        if p.stat().st_size!=item['bytes'] or sha(p)!=item['sha256']:raise ValueError('Prepared actual input changed')
        files['inputs/'+item['relative_path']]=p
    for directory,names in SOURCE_FILES.items():
        for name in names:
            path=ROOT/directory/name
            if path.is_file():files['source/'+directory+'/'+name]=path
            elif name!='__init__.py':raise FileNotFoundError(path)
    for name in ('research/__init__.py','research/pusht_act_pool_20261021/__init__.py'):
        if (ROOT/name).is_file():files['source/'+name]=ROOT/name
    from research.pusht_dataset192_20261022.admission import selection
    a=read(inputs/'source_data/ADMISSION_INPUTS.json');c=read(inputs/'EXPORT_CONFIG.json');selected=selection(a['records'],a['audits'],c)
    refs=read(inputs/'RAW_REFERENCES.json')
    if set(refs)!={str(r) for r in selected['large_roots']} or len(refs)!=96:raise ValueError('Actual archive set differs from admitted selection')
    if sum(v['bytes'] for v in refs.values())!=2495887360:raise ValueError('Fixed source archive total changed')
    manifest={name:dict(bytes=p.stat().st_size,sha256=sha(p)) for name,p in files.items()}
    archive=destination/'SOURCE_PACKET.tar'
    with tarfile.open(archive,'x') as tar:
        for name,p in sorted(files.items()):
            info=tar.gettarinfo(str(p),arcname=name);info.mtime=0
            with p.open('rb') as f:tar.addfile(info,f)
        raw=json.dumps(manifest,sort_keys=True).encode();info=tarfile.TarInfo('PACKET_MANIFEST.json');info.size=len(raw);tar.addfile(info,io.BytesIO(raw))
    cold=destination/'independent_source_root';cold.mkdir()
    with tarfile.open(archive) as tar:tar.extractall(cold,filter='data')
    # Actual input bytes and selection are read at another source/data root.
    code="import sys,json;from pathlib import Path;p=Path(sys.argv[1]);sys.path.insert(0,str(p/'source'));from research.pusht_dataset192_20261022.admission import selection;from research.pusht_dataset192_20261022.export import export_pool;from research.pusht_dataset192_20261022.package import finalize;a=json.loads((p/'inputs/source_data/ADMISSION_INPUTS.json').read_bytes());c=json.loads((p/'inputs/EXPORT_CONFIG.json').read_bytes());s=selection(a['records'],a['audits'],c);assert len(s['large_roots'])==96 and len(s['small_roots'])==24;print('REAL192_INPUTS_COLD_SELECTION96_24_PASS_ARRAY_EXPORT_NOT_RUN')"
    result=subprocess.run([sys.executable,'-I','-B','-c',code,str(cold)],cwd=destination,capture_output=True,text=True,timeout=60)
    if result.returncode:raise RuntimeError('Cold source/input reader failed: '+result.stderr[-2000:])
    proof=dict(status='REAL_INPUT_SOURCE_PACKET_READY_NOT_ARRAYS_EXPORTED',source_packet=str(archive),sha256=sha(archive),bytes=archive.stat().st_size,
               source_inputs=manifest,pool_contract_id=receipt['pool_contract_id'],collection_contract_id=receipt['collection_contract_id'],
               raw_archive_count=96,raw_download_bytes=2495887360,cold_readback=result.stdout.strip(),native=0,model=0,training=0,VM=0)
    write(destination/'DELIVERY.json',proof);return proof

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--destination',required=True);a=p.parse_args();v=prepare(a.destination);print(json.dumps({k:v[k] for k in ('status','source_packet','sha256','bytes','cold_readback')}))
