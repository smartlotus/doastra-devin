"""Freeze a distinct restore-only probe using the current003 timing envelope."""
import argparse
import ast
import json
from pathlib import Path

from research.pusht_formal_act_20261024.portable_unit.manifest import atomic,read,sha
from .prepare_unit import ROOT,source_bundle,TIMING
from .dataset_transport import validate
from .mounted_reference import SCOPE,ROLE


def prepare(packet,destination):
    packet,destination=Path(packet),Path(destination)
    if destination.exists():raise FileExistsError('Frozen qualifier already exists; reconcile only')
    package=validate(packet)
    if package['role']!=ROLE or package['scope']!=SCOPE:
        raise ValueError('Only the qualified reference packet is allowed')
    original=ROOT/'.runtime/b1_remaining_kaggle_20261025/prepared003/dose30_seed886102'
    binding=read(original/'BINDING.json');reference=read(packet/'B1_REFERENCE.json')
    revision=source_bundle()[3]
    if (sha(original/'notebook.ipynb')!=binding['notebook_sha256']
            or binding['runtime_revision_sha256']!=revision
            or reference['target_runtime_revision_sha256']!=revision):
        raise ValueError('Exact current003 timing/source required')
    nb=read(original/'notebook.ipynb');code=''.join(nb['cells'][0]['source'])
    worker=Path(__file__).with_name('mounted_reference.py')
    overlay={worker.relative_to(ROOT).as_posix():dict(text=worker.read_bytes().decode('utf-8'),sha256=sha(worker))}
    marker='for name,ref in OVERLAY.items():'
    if code.count(marker)!=1:raise ValueError('Overlay insertion differs')
    code=code.replace(marker,'OVERLAY.update('+repr(overlay)+')\n'+marker,1)
    pin=dict(reference_sha256=sha(packet/'B1_REFERENCE.json'),capsule_sha256=reference['capsule_sha256'],
             capsule_bytes=reference['capsule_bytes'],target_runtime_revision_sha256=revision)
    begin=code.index(' SEGMENT_UNIT=');end=code.index('\nfinally:',begin)
    body=''' pin_path=root/'REFERENCE_PIN.json';pin_path.write_text(json.dumps(REFERENCE_PIN))
 resolved=root/'RESOLVED_REFERENCE.json'
 input_limit=420-(time.monotonic()-started)-30
 assert input_limit>0,'No input verification lease remains'
 input_code="from pathlib import Path; import json,sys; from research.b1_remaining_kaggle_20261025.mounted_reference import resolve; result=resolve(Path('/kaggle/input'),json.loads(Path(sys.argv[1]).read_text())); Path(sys.argv[2]).write_text(json.dumps(result))"
 input_status=supervise([str(python),'-B','-c',input_code,str(pin_path),str(resolved)],root/'input-verification',cwd=base,env=env,seconds=input_limit,grace=30)
 assert input_status['returncode']==0 and not input_status['timed_out'],'Bounded mounted input verification failed'
 assert time.monotonic()-started<420,'No model construction after setup deadline'
 child=root/'child'
 argv=[str(python),'-B','-m','research.b1_remaining_kaggle_20261025.mounted_reference','--dataset',str(dataset),'--resolved',str(resolved),'--output',str(child/'result')]
 status=supervise(argv,child,cwd=base,env=env,seconds=1800,grace=30)
 archive_code="from pathlib import Path; import json,sys; from research.b1_exposure_screen_20261025.supervisor import archive_closed; r=archive_closed(Path(sys.argv[1]),Path(sys.argv[2])); Path(sys.argv[3]).write_text(json.dumps(r,indent=2))"
 archive_status=supervise([str(python),'-B','-c',archive_code,str(child),str(root/'RESULTS.tar'),str(root/'ARCHIVE.json')],root/'archive-operation',cwd=base,env=env,seconds=90,grace=30)
 assert archive_status['returncode']==0 and not archive_status['timed_out'],'Bounded archive failed'
 elapsed=time.monotonic()-started
 (root/'LEASE.json').write_text(json.dumps(dict(scope='B1_SEGMENT003_MOUNTED_REFERENCE_QUAL001',elapsed_seconds=elapsed,provider_seconds=2400,release_reserve_seconds=30,target_runtime_revision_sha256=REFERENCE_PIN['target_runtime_revision_sha256'])))
 assert elapsed<2370,'Release reserve exhausted'
 assert status['returncode']==0 and not status['timed_out'],'Qualified reference failed; no replay'
 terminal=json.loads((child/'result/TERMINAL.json').read_text())
 assert terminal['status']=='COMPLETE','Incomplete reference operation'
 print(json.dumps(terminal))
'''
    code=code[:begin]+' REFERENCE_PIN='+repr(pin)+'\n'+body+code[end:]
    for name in ('qual','source','runtime','data'):
        code=code.replace('b1_segment003_000_'+name,'b1_mounted_reference001_'+name)
    ast.parse(code)
    nb['cells']=[dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=code.splitlines(True))]
    destination.mkdir(parents=True,exist_ok=False);atomic(destination/'notebook.ipynb',nb)
    result=dict(scope=SCOPE,status='MOUNTED_REFERENCE_PREPARED_NOT_ADMITTED',
        notebook_sha256=sha(destination/'notebook.ipynb'),worker_sha256=sha(worker),
        template_notebook_sha256=binding['notebook_sha256'],target_runtime_revision_sha256=revision,
        packet_id=package['packet_id'],dataset_ref=package['dataset_ref'],pin=pin,timing=TIMING,
        policy_constructions=1,validation_calls=1,optimizer_calls=0,formal_updates=0,native_calls=0,
        automatic_replay=False,provider_submission_allowed=False,
        distinction='Existing engineering step2 reference; never formal initial0 or a training predecessor',
        missing=['Private index/full-byte readback','Current exact stop route','Provider source/runtime/release acceptance'])
    atomic(destination/'BINDING.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--packet',required=True);p.add_argument('--destination',required=True)
    a=p.parse_args();print(json.dumps(prepare(a.packet,a.destination)))
