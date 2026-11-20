"""Offline exact mounted-input catalog; no provider or credential access."""
import hashlib
import json
from pathlib import Path
import tarfile

ROOT=Path(__file__).resolve().parents[3]
REPORT=ROOT/'reports/act_time_kaggle_20261026/revision006'
BOUND=ROOT/'.runtime/kaggle_adapter_20261024/act_time_packet_bound024'
PACKET='lotus30/doastra-act-time-formal36-bound-20261025-v7'
TRAINING='lotus30/doastra-original-cp313-environment-20261024-v2'
RUNTIME='lotus30/act-exact-runtime-cpu001-input'
FIXTURE='lotus30/doastra-act-fixture-raw-20261025'
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def build():
    index=read(REPORT/'PROVIDER_PACKET_INDEX_002.json')
    if index['private'] is not True or index['version']!=1 or not index['index_complete']:raise ValueError('Packet index incomplete')
    training=read(REPORT/'PROVIDER_INPUT_INDEX_001.json')['datasets'][TRAINING]
    fixture=read(REPORT/'PROVIDER_FIXTURE_INDEX_003.json')['datasets'][FIXTURE]
    for item in (training,fixture):
        if item['private'] is not True or item['version']!=1:raise ValueError('Private version1 required')
    members={}
    for p in sorted(BOUND.rglob('*')):
        if not p.is_file() or '__pycache__' in p.parts:continue
        name=p.relative_to(BOUND).as_posix()
        if name=='dataset-metadata.json':continue # Kaggle control metadata, not scientific input.
        ref,source=PACKET,name
        if name=='qualification_source/fixture_package/qualification_fixture.tar':
            ref,source=FIXTURE,'qualification_fixture.bin'
            actual=fixture['indexed_files']
        else:actual=index['indexed_files']
        if actual.get(source)!=p.stat().st_size:raise ValueError('Indexed original member missing: '+name)
        members[name]=dict(ref=ref,source=source,bytes=p.stat().st_size,sha256=sha(p))
    archive=ROOT/'.runtime/kaggle_adapter_20261024/environment_upload001/environment.tar'
    with tarfile.open(archive) as t:
        raw=t.extractfile('manifest.json').read()
    if hashlib.sha256(raw).hexdigest()!='008c68fb8cbf2ba08c103d5770bafb1138259768b409dcbe286d4e78fa192c0c':raise ValueError('Training manifest differs')
    manifest=json.loads(raw)
    for row in manifest['assets']:
        if training['indexed_files'].get(row['relative_path'])!=row['size_bytes']:raise ValueError('Training index differs')
    runtime=read(ROOT/'reports/act_eval_resume_20261024/cpu_runtime001_evidence/INPUT_READBACK.json')
    return dict(schema='acttime.launch007.assets.v1',package=members,runtime=runtime['files'],
        training_manifest_sha256=hashlib.sha256(raw).hexdigest(),training_manifest=manifest,
        refs=[PACKET,TRAINING,RUNTIME,FIXTURE],versions={r:1 for r in (PACKET,TRAINING,RUNTIME,FIXTURE)},
        native=dict(file_id='1Wrf7P29z4Qub-NUI02LKOFGdpx0NhGSD',bytes=34088960,
            sha256='6cf319965ab52bbeb48c49dd918c0f3e9496070478405921738956ec85057378',
            manifest_sha256='198c2e4592432598ceb3180917f39a653bd496988eebdf3abc1d1171103e3bc6'),
        evidence={p.name:sha(p) for p in [REPORT/'PROVIDER_PACKET_INDEX_002.json',REPORT/'PROVIDER_INPUT_INDEX_001.json',REPORT/'PROVIDER_FIXTURE_INDEX_003.json']})
