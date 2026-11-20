"""Build separate one-update cross-kernel qualification, reusing fixed bootstrap."""
import ast
import json
from pathlib import Path
from research.pusht_formal_act_20261024.portable_unit.manifest import sha, atomic
from .submit_qualification import NOTEBOOK_SHA, SLUG as PREDECESSOR
from .cross_kernel import ARCHIVE_SHA

ROOT=Path(__file__).resolve().parents[2]
REPORT=ROOT/'reports/b1_remaining_kaggle_20261025'


def prepare():
    source=Path(__file__).with_name('qualification001.ipynb')
    if sha(source)!=NOTEBOOK_SHA: raise ValueError('Original bootstrap differs')
    nb=json.loads(source.read_bytes());code=''.join(nb['cells'][0]['source'])
    rel='research/b1_remaining_kaggle_20261025/cross_kernel.py'
    raw=(ROOT/rel).read_bytes();ast.parse(raw)
    marker='for name,ref in OVERLAY.items():'
    assert code.count(marker)==1
    code=code.replace(marker,'OVERLAY['+repr(rel)+']='+repr(dict(text=raw.decode(),sha256=sha(ROOT/rel)))+'\n'+marker)
    for old,new in [('b1_remaining_qual001','b1_cross_kernel001'),
                    ('b1_remaining_source001','b1_cross_kernel_source001'),
                    ('b1_remaining_runtime001','b1_cross_kernel_runtime001'),
                    ('b1_remaining_data001','b1_cross_kernel_data001')]:
        code=code.replace(old,new)
    begin=code.index(" for phase in ('continuous','restored'):");end=code.index('\nfinally:',begin)
    code=code[:begin]+''' archives=[p for p in Path('/kaggle/input').rglob('continuous.tar') if p.stat().st_size==291051520]
 exact=[]
 for p in archives:
  with p.open('rb') as f:
   if hashlib.file_digest(f,'sha256').hexdigest()=='''+repr(ARCHIVE_SHA)+''':exact.append(p)
 assert len(exact)==1,'Exact original provider capsule not mounted'
 child=root/'child'
 argv=[str(python),'-B','-m','research.b1_remaining_kaggle_20261025.cross_kernel','--dataset',str(dataset),'--archive',str(exact[0]),'--output',str(child/'result')]
 status=supervise(argv,child,cwd=base,env=env,seconds=240,grace=30)
 receipt=archive_closed(child,root/'RESULTS.tar')
 (root/'ARCHIVE.json').write_text(json.dumps(receipt,indent=2))
 assert status['returncode']==0 and not status['timed_out'],'Cross-kernel qualification failed; no replay'
 print((child/'result/QUALIFICATION.json').read_text())
'''+code[end:]
    ast.parse(code)
    nb['cells'][0]['source']=code.splitlines(True)
    destination=Path(__file__).with_name('cross_kernel001.ipynb')
    with destination.open('x',encoding='utf-8',newline='\n') as f:json.dump(nb,f,ensure_ascii=False,indent=1)
    atomic(REPORT/'CROSS_KERNEL_PLAN_001.json',dict(scope='B1_CROSS_KERNEL_QUAL001',
        question='Does the full ACT split reproduce the next update on a different Kaggle VM?',
        notebook_sha256=sha(destination),worker_sha256=sha(ROOT/rel),
        predecessor_ref=PREDECESSOR,predecessor_kernel=140710099,predecessor_version=1,
        predecessor_archive_sha256=ARCHIVE_SHA,
        acceptance_sha256=sha(REPORT/'QUALIFICATION_ACCEPTANCE_001.json'),
        policy_constructions=1,optimizer_calls=1,formal_updates=0,native_calls=0,
        child_seconds=240,child_grace=30,provider_seconds=2400,
        automatic_replay=False,provider_persistence_verified=False,
        authorization='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016'))
    print(sha(destination))


if __name__=='__main__':prepare()
