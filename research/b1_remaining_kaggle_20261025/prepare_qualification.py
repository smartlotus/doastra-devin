"""Seal a fresh finite three-update qualifier using existing indexed inputs."""
import ast
import hashlib
import json
from pathlib import Path
from research.pusht_formal_act_20261024.portable_unit.manifest import atomic, sha

ROOT=Path(__file__).resolve().parents[2]
BASE_SHA='a66cdc0d16bdbbe26be2103a62931c7e5b93b6a0d72f7848a301fa8c93b29969'


def prepare():
    source=ROOT/'research/b1_exposure_screen_20261025/qualification001.ipynb'
    if sha(source)!=BASE_SHA:raise ValueError('Original proven environment bootstrap changed')
    notebook=json.loads(source.read_bytes())
    code='\n'.join(''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code')
    overlay={}
    names=[f'research/b1_remaining_kaggle_20261025/{name}.py' for name in
           ('restore_inputs','host_commit','segment_backend','gpu_qualification')]
    names+=['research/pusht_formal_act_20261024/portable_unit/manifest.py']
    for rel in names:
        raw=(ROOT/rel).read_bytes();ast.parse(raw)
        overlay[rel]=dict(text=raw.decode('utf-8'),sha256=hashlib.sha256(raw).hexdigest())
    insertion="OVERLAY="+repr(overlay)+"\n"+'''for name,ref in OVERLAY.items():
 dest=base/name
 assert not dest.exists()
 raw=ref['text'].encode('utf-8');assert hashlib.sha256(raw).hexdigest()==ref['sha256']
 dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(raw)
(root/'SOURCE_OVERLAY.json').write_text(json.dumps({k:v['sha256'] for k,v in OVERLAY.items()},indent=2))
'''
    assert code.count('sys.path.insert(0,str(base))')==1
    code=code.replace('sys.path.insert(0,str(base))',insertion+'sys.path.insert(0,str(base))')
    code=code.replace('b1_exposure_qual001','b1_remaining_qual001')
    code=code.replace('b1_exposure_source001','b1_remaining_source001')
    code=code.replace('b1_exposure_runtime001','b1_remaining_runtime001')
    code=code.replace('b1_exposure_data001','b1_remaining_data001')
    old="stage_code='from research.b1_exposure_screen_20261025.staging import stage; import sys; stage(sys.argv[1],sys.argv[2])'"
    assert old in code
    code=code.replace(old,"stage_code=\"from research.pusht_formal_act_20261024.portable_unit.manifest import stage; from research.b1_exposure_screen_20261025.staging import DATA_SHA; import sys; stage(sys.argv[1],DATA_SHA,sys.argv[2])\"")
    begin=code.index(" child=root/'child'");end=code.index('\nfinally:',begin)
    code=code[:begin]+''' for phase in ('continuous','restored'):
  child=root/phase
  argv=[str(python),'-B','-m','research.b1_remaining_kaggle_20261025.gpu_qualification','--phase',phase,'--dataset',str(dataset),'--output',str(child/'result')]
  if phase=='restored':
   first=root/'continuous'/'result'
   argv+=['--first',str(first),'--record-sha',hashlib.sha256((first/'STAGE1.json').read_bytes()).hexdigest()]
  status=supervise(argv,child,cwd=base,env=env,seconds=240,grace=30)
  receipt=archive_closed(child,root/(phase+'.tar'))
  (root/(phase+'_ARCHIVE.json')).write_text(json.dumps(receipt,indent=2))
  assert status['returncode']==0 and not status['timed_out'], 'Qualification phase failed; no replay'
 print((root/'restored/result/QUALIFICATION.json').read_text())
'''+code[end:]
    ast.parse(code)
    notebook['cells']=[dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=code.splitlines(True))]
    destination=ROOT/'research/b1_remaining_kaggle_20261025/qualification001.ipynb'
    with destination.open('x',encoding='utf-8',newline='\n') as f:
        json.dump(notebook,f,ensure_ascii=False,indent=1)
    binding=dict(status='QUALIFIER_PREPARED_NOT_SUBMITTED',scope='B1_REMAINING_KAGGLE_CROSS_PROCESS_QUAL001',
        notebook_sha256=sha(destination),original_bootstrap_sha256=BASE_SHA,
        overlay={k:v['sha256'] for k,v in overlay.items()},policy_constructions=2,
        optimizer_calls=3,formal_optimizer_updates=0,native_calls=0,
        child_seconds=240,child_grace_seconds=30,provider_seconds=2400,
        automatic_replay=False,provider_persistence_verified=False,cross_kernel_verified=False,
        authorization='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016')
    atomic(ROOT/'reports/b1_remaining_kaggle_20261025/QUALIFICATION_BINDING_001.json',binding)
    print(binding['notebook_sha256'])


if __name__=='__main__':prepare()
