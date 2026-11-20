"""Export an already qualified ACT state for a distinct mounted-state probe.

This is never a formal predecessor, fresh initialization or a new training
result. The original source archive and all frozen scientific state stay intact.
"""
import argparse
import json
from pathlib import Path
import shutil
import tarfile

from research.pusht_formal_act_20261024.portable_unit.manifest import atomic,read,sha,digest
from .segment_collection import reference_capsule
from .prepare_unit import ROOT,source_bundle,TIMING
from .cross_kernel import ARCHIVE_SHA
from .gpu_qualification import SCOPE as ORIGINAL_SCOPE,FIELDS
from research.pusht_formal_act_20261024.portable_unit.state import fingerprint

SCOPE='B1_SEGMENT003_MOUNTED_REFERENCE_QUAL001'
ROLE='QUALIFIED_REFERENCE_ONLY'


def package(destination):
    destination=Path(destination)
    if destination.exists():raise FileExistsError('Existing reference packet; reconcile, do not replace')
    original=reference_capsule()  # Verifies archive SHA and accepted raw field fingerprints.
    if (original['identity']!=digest(ORIGINAL_SCOPE) or original['step']!=2
            or original['sampled_windows']!=8 or original['validation_history']!=[]):
        raise ValueError('Exact original qualification step2 required')
    archive=ROOT/'reports/b1_remaining_kaggle_20261025/qualification_output001/b1_remaining_qual001/continuous.tar'
    accepted_path=ROOT/'reports/b1_remaining_kaggle_20261025/QUALIFICATION_ACCEPTANCE_001.json'
    accepted=read(accepted_path)
    with tarfile.open(archive) as stream:
        members=[m for m in stream if m.name=='result/step2.pt']
        if len(members)!=1 or not members[0].isfile() or not 0<members[0].size<1024**3:
            raise ValueError('One bounded reference capsule required')
        stage=json.loads(stream.extractfile('result/STAGE1.json').read())
        destination.mkdir(parents=True,exist_ok=False)
        with stream.extractfile(members[0]) as src,(destination/'state.pt').open('xb') as dst:
            shutil.copyfileobj(src,dst)
    capsule=destination/'state.pt'
    if sha(capsule)!=stage['final']['sha256'] or capsule.stat().st_size!=stage['final']['bytes']:
        raise ValueError('Exported reference differs from original save journal')
    reference=dict(schema='b1.qualified-reference.v1',role=ROLE,scope=SCOPE,
        original_scope=ORIGINAL_SCOPE,original_provider=accepted['provider_identity'],
        original_archive_sha256=ARCHIVE_SHA,original_acceptance_sha256=sha(accepted_path),
        original_owner=stage['owner'],model=dict(id='qualification',dose=30,seed=886102),
        identity=original['identity'],step=2,sampled_windows=8,
        capsule_sha256=sha(capsule),capsule_bytes=capsule.stat().st_size,
        field_fingerprints={k:fingerprint(original[k]) for k in FIELDS},
        runtime=original['platform'],target_runtime_revision_sha256=source_bundle()[3],
        formal_predecessor=False,formal_updates=0)
    atomic(destination/'B1_REFERENCE.json',reference)
    files={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in destination.iterdir()}
    value=dict(schema='b1.predecessor-input.v1',role=ROLE,scope=SCOPE,files=files,
        private=True,version=1,automatic_replay=False,model_input_admitted=False)
    value['packet_id']=digest(value)
    name='b1-mounted-reference-qual001-'+value['packet_id'][:10]
    value['dataset_ref']='lotus30/'+name
    atomic(destination/'PACKET.json',value)
    atomic(destination/'dataset-metadata.json',dict(title=name,id=value['dataset_ref'],licenses=[dict(name='CC0-1.0')]))
    return value


def main():
    p=argparse.ArgumentParser();p.add_argument('--destination',required=True);a=p.parse_args()
    result=package(a.destination)
    print(json.dumps(dict(status='QUALIFIED_REFERENCE_PACKAGED_NOT_LAUNCH_ADMISSION',
        dataset_ref=result['dataset_ref'],packet_id=result['packet_id'],files=result['files'])))


if __name__=='__main__':main()
