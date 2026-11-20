"""Stage actual MX inputs in a fresh original namespace; no cloud side effects."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from research.pusht_act_pool_20261021.portable_unit.manifest import read,sha,digest,atomic

ROOT=Path(__file__).resolve().parents[2]

def assemble(target):
    target=Path(target).resolve();target.relative_to(ROOT)
    target.mkdir(parents=True,exist_ok=False)
    source=ROOT/'reports/act_time_mix_20261021/local/output_source_closure_1792750919707531200'
    old=read(source/'RESULT.json');archive=source/'sources.tar'
    if sha(archive)!=old['source_archive_sha256']:raise ValueError('Original source closure differs')
    with tarfile.open(archive) as tf:
        for m in tf:
            if not m.isfile() or m.name not in old['files_sha256']:raise ValueError('Unexpected source')
            p=target/m.name;p.resolve().relative_to(target);p.parent.mkdir(parents=True,exist_ok=True)
            p.write_bytes(tf.extractfile(m).read())
            if sha(p)!=old['files_sha256'][m.name]:raise ValueError('Original source bytes differ')
    for name in ('inputs.py','cloud_inputs.py','final_archive.py','data_acceptance.py','cloud_entry.py','range_inputs.py'):
        (target/'research/act_time_mix_20261021/formal_v1'/name).write_bytes((Path(__file__).parent/name).read_bytes())
    def put(name,raw):
        p=target/name;p.parent.mkdir(parents=True,exist_ok=True)
        if p.exists():
            if p.read_bytes()!=raw:raise ValueError('Asset collision: '+name)
        else:
            with p.open('xb') as out:out.write(raw)
        return dict(path=name,bytes=p.stat().st_size,sha256=sha(p))
    def original(ref):
        p=ROOT/ref['path']
        if p.stat().st_size!=ref['bytes'] or sha(p)!=ref['sha256']:raise ValueError('Original asset changed')
        return put(ref['path'],p.read_bytes())
    for name in ('research/b1_range_restore_20261024.py',
                 'research/pusht_formal_act_20261024/portable_unit/access_boundary.py',
                 'research/pusht_formal_act_20261024/portable_unit/manifest.py'):
        put(name,(ROOT/name).read_bytes())
    put('mx_io_common.py',(ROOT/'reports/branch1_fresh120_prepare_20261023/io_common.py').read_bytes())
    c=read(target/'plans/act_time_mix_20261021/FORMAL_V1.json')
    for key in ('root_registration','world','scene'):original(c[key])
    for ref in c['native_assets']:original(ref)
    for key in ('observation_gate','fixture_reader','rules','fixture','native_environment'):original(c['prefix'][key])
    for key,name in [('data','manifest.json'),('data_admission','ADMISSION_RECEIPT.json'),('data_provider','DATASET_PROVIDER_REF.json')]:
        c[key]=put('inputs/data/'+name,(ROOT/'deliverables/pusht_dataset192_20261022'/name).read_bytes())
    provider=read(target/c['data_provider']['path'])
    proof=provider['post_release_readback_receipt']
    c['data_publication_proof']=put('inputs/data/FINAL_ACCEPTANCE.json',(ROOT/proof['path']).read_bytes())
    c['data_materialization']='CLOUD_VERIFIED_INPUTS'
    packet=ROOT/'reports/pusht_vm_loss_recovery_20261024/package001/SOURCE_PACKET.tar'
    if sha(packet)!='0901cdf02f29143bbcf0b7859800f918880e65c91c6b6244bc02a726fba0a209':raise ValueError('Training packet changed')
    with tarfile.open(packet) as tf:
        config=tf.extractfile('formal/model_assets/config.json').read()
        backbone=json.loads(tf.extractfile('formal/evidence/BACKBONE_PROVIDER_REF.json').read())['provider_receipt']
    base=ROOT/'reports/pusht_vm_loss_recovery_20261024/gpu001/recovery002/RETURNED/outputs/deliverables/pusht_formal_act_20261022/96_7101'
    refs={}
    for key,name in [('manifest','MODEL_MANIFEST.json'),('provider','CHECKPOINT_PROVIDER_REF.json'),('receipt','FINAL_COMMITTED.json')]:
        refs[key]=put('inputs/model/'+name,(base/name).read_bytes())
    model=read(target/refs['manifest']['path']);m=read(target/c['data']['path'])
    refs.update(model_id='96_7101',dose=96,seed=7101,step=5000,
        checkpoint_identity=model['identity'],data_contract_id=m['contract_id'],stats_sha256=digest(m['stats']),
        config=put('inputs/model/config.json',config),
        backbone=dict(path='inputs/model/resnet18-f37072fd.pth',bytes=backbone['bytes'],sha256=backbone['sha256']),
        checkpoint=dict(path='inputs/model/checkpoint.pt',bytes=model['checkpoint_bytes'],sha256=model['checkpoint_sha256']))
    c['initial_model']=refs
    evaluator='research/act_time_mix_20261021/formal_v1/native.py'
    c['evaluator']=put(evaluator,(target/evaluator).read_bytes())
    c['status']='ACTUAL_METADATA_BOUND_CLOUD_FULL_READER_REQUIRED'
    downloads=dict(checkpoint_archive=read(target/refs['provider']['path']),backbone=backbone)
    atomic(target/'MX_CONTRACT.json',c);atomic(target/'INPUT_DOWNLOADS.json',downloads)
    code='''import sys,json
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from research.act_time_mix_20261021.formal_v1.cloud_inputs import metadata_ready
from research.act_time_mix_20261021.formal_v1.inputs import read
p=Path(sys.argv[1]);r=metadata_ready(p,read(p/'MX_CONTRACT.json'),read(p/'INPUT_DOWNLOADS.json'))
print(r['status'])
'''
    child=subprocess.run([sys.executable,'-I','-B','-c',code,str(target)],cwd=target,capture_output=True,text=True)
    atomic(target/'METADATA_READER.json',dict(returncode=child.returncode,stdout=child.stdout,stderr=child.stderr))
    if child.returncode:raise RuntimeError('Actual metadata reader failed; evidence retained')
    result=dict(status='ACTUAL_MX_INPUT_METADATA_BOUND_CLOUD_RESTORE_PENDING',metadata_reader=child.stdout.strip(),
        contract_sha256=sha(target/'MX_CONTRACT.json'),updates=500,episodes=24,model_loads=0,cloud_calls=0,
        remaining='Runtime profile, complete deployment freeze, host admission, full cloud input restore and same-VM prefix')
    atomic(target/'ASSEMBLED.json',result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--target',required=True);a=p.parse_args()
    print(json.dumps(assemble(a.target)))
