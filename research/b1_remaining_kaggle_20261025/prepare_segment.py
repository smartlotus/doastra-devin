"""Prepare one source-bound B1 initial0 notebook; never submit it."""
import ast
import hashlib
import json
from pathlib import Path
from research.pusht_formal_act_20261024.portable_unit.manifest import atomic, digest, read, sha
from .segment_schedule import build

ROOT=Path(__file__).resolve().parents[2]
BASE_SHA='c4086cd103d2d7daf62ca4c09b682f3d44db29219c73ae99f37bdb0c08726225'
DEST=ROOT/'research/b1_remaining_kaggle_20261025/segment_initial0_001.ipynb'
REPORT=ROOT/'reports/b1_remaining_kaggle_20261025/SEGMENT_INITIAL0_BINDING_001.json'


def prepare():
    if DEST.exists() or REPORT.exists():
        raise FileExistsError('Existing segment preparation requires reconciliation')
    source=ROOT/'research/b1_remaining_kaggle_20261025/qualification001.ipynb'
    if sha(source)!=BASE_SHA:raise ValueError('Qualified bootstrap source changed')
    contract=read(ROOT/'.runtime/b1_remaining_kaggle_20261025/original_inputs001/cubeplace_contract.json')
    prefix=read(ROOT/'reports/b1_remaining_kaggle_20261025/COMPLETED_PREFIX_001.json')
    unit=build(contract,prefix)['units'][0]
    overlay={}
    for rel in ('research/b1_remaining_kaggle_20261025/segment_entry.py',
                'research/b1_remaining_kaggle_20261025/segment_worker.py',
                'research/b1_remaining_kaggle_20261025/segment_schedule.py'):
        raw=(ROOT/rel).read_bytes();ast.parse(raw)
        overlay[rel]=dict(text=raw.decode('utf-8'),sha256=hashlib.sha256(raw).hexdigest())
    runtime_revision=hashlib.sha256(json.dumps(overlay,sort_keys=True).encode()).hexdigest()
    nb=json.loads(source.read_bytes());code=''.join(nb['cells'][0]['source'])
    marker='for name,ref in OVERLAY.items():'
    addition='''for rel,ref in SEGMENT_OVERLAY.items():\n OVERLAY[rel]=ref\n'''
    code=code.replace(marker,'SEGMENT_OVERLAY='+repr(overlay)+'\n'+addition+marker,1)
    begin=code.index(" for phase in ('continuous','restored'):")
    end=code.index('\nfinally:',begin)
    segment_code=''' unit_path=root/'UNIT.json'
 unit_path.write_text(json.dumps(SEGMENT_UNIT,indent=2))
 child=root/'child'
 argv=[str(python),'-B','-m','research.b1_remaining_kaggle_20261025.segment_entry',
       '--dataset',str(dataset),'--output',str(child/'result'),'--unit',str(unit_path),
       '--runtime-revision',SEGMENT_RUNTIME_REVISION,'--seconds','2400','--reserve','30']
 status=supervise(argv,child,cwd=base,env=env,seconds=2400,grace=30)
 receipt=archive_closed(child,root/'RESULTS.tar')
 (root/'ARCHIVE.json').write_text(json.dumps(receipt,indent=2))
 assert status['returncode']==0 and not status['timed_out'],'Segment failed; no replay'
 print((child/'result/TERMINAL.json').read_text())
'''
    code=code[:begin]+' SEGMENT_UNIT='+repr(unit)+'\n SEGMENT_RUNTIME_REVISION='+repr(runtime_revision)+'\n'+segment_code+code[end:]
    ast.parse(code)
    nb['cells']=[dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=code.splitlines(True))]
    with DEST.open('x',encoding='utf-8',newline='\n') as stream:json.dump(nb,stream,ensure_ascii=False,indent=1)
    binding=dict(status='SEGMENT_INITIAL0_PREPARED_NOT_SUBMITTED',unit=unit,
        notebook_sha256=sha(DEST),bootstrap_sha256=BASE_SHA,
        overlay={k:v['sha256'] for k,v in overlay.items()},runtime_revision_sha256=runtime_revision,
        provider_seconds=2400,child_seconds=2400,child_grace_seconds=30,
        automatic_replay=False,provider_persistence_verified=False,formal_result=False)
    atomic(REPORT,binding)
    print(binding['notebook_sha256'])
    return binding


if __name__=='__main__':prepare()
