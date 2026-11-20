"""Prepare an executable, immutable notebook for any exact B1 segment.

Training units require actual host-accepted predecessor bytes at preparation;
future hashes are never guessed. Preparation makes no provider/model calls.
This prospective timing revision retains the 2400s lease/105600s campaign cap.
It does not modify or admit the earlier frozen initial0 notebook.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path

from research.pusht_formal_act_20261024.portable_unit.manifest import atomic, read, sha, digest
from research.kaggle_adapter_20261024.resource_policy import build_policy, validate_policy
from .prepare_segment import BASE_SHA, ROOT
from .predecessor_input import bind
from .segment_schedule import build
from .segment_controller import load as load_controller, next_unit

TIMING = dict(provider_seconds=2400, setup_seconds=420, child_seconds=1800,
              child_grace_seconds=30, archive_seconds=120, release_seconds=30,
              save_reserve_seconds=30)
FILES = ('segment_entry.py', 'segment_worker.py', 'segment_schedule.py', 'predecessor_input.py')


def source_bundle():
    source = ROOT/'research/b1_remaining_kaggle_20261025/qualification001.ipynb'
    if sha(source) != BASE_SHA:
        raise ValueError('Qualified bootstrap bytes changed')
    nb = json.loads(source.read_bytes())
    code = ''.join(nb['cells'][0]['source'])
    overlay = {}
    for name in FILES:
        path = Path(__file__).with_name(name)
        raw = path.read_bytes()
        ast.parse(raw)
        overlay[path.relative_to(ROOT).as_posix()] = dict(
            text=raw.decode('utf-8'), sha256=hashlib.sha256(raw).hexdigest())
    identity = dict(bootstrap_sha256=BASE_SHA, renderer_sha256=sha(Path(__file__)),
                    overlay={k:v['sha256'] for k,v in overlay.items()}, timing=TIMING)
    return nb, code, overlay, digest(identity)


def prepare(unit_id, destination, *, predecessor_receipt=None, capsule=None, controller=None):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError('Prepared output is immutable; reconcile instead of overwriting')
    contract = read(ROOT/'.runtime/b1_remaining_kaggle_20261025/original_inputs001/cubeplace_contract.json')
    prefix = read(ROOT/'reports/b1_remaining_kaggle_20261025/COMPLETED_PREFIX_001.json')
    units = build(contract, prefix)['units']
    matches = [(i,u) for i,u in enumerate(units) if u['id'] == unit_id]
    if len(matches) != 1:
        raise ValueError('Exact original schedule unit required')
    index, unit = matches[0]
    nb, code, overlay, revision = source_bundle()
    pin = None
    if unit['fresh_initialization']:
        if predecessor_receipt is not None or capsule is not None:
            raise ValueError('Fresh model forbids warmstart')
    else:
        if predecessor_receipt is None or capsule is None or controller is None:
            raise ValueError('Actual accepted predecessor receipt, full capsule and controller required')
        binding = bind(predecessor_receipt, capsule, unit, revision)
        accepted = read(predecessor_receipt)
        state = load_controller(controller)
        if (state['runtime_revision_sha256'] != revision
                or next_unit(controller,contract=contract,prefix=prefix) != unit
                or not state['committed_units']):
            raise ValueError('Controller does not admit this exact next unit')
        previous = state['committed_units'][-1]
        if (previous['receipt_sha256'] != digest(accepted)
                or previous['unit_id'] != unit['restore_from']
                or previous['capsule_sha256'] != binding['capsule_sha256']
                or previous['archive_sha256'] != accepted['archive_sha256']):
            raise ValueError('Predecessor differs from controller-committed acceptance')
        pin = dict(receipt_sha256=binding['source_acceptance_sha256'],
                   capsule_sha256=binding['capsule_sha256'], capsule_bytes=accepted['capsule_bytes'],
                   provider=accepted['provider'])
    policy = build_policy('b1-'+unit_id.replace('/', '-')+'-segment003',
        purpose='Original B1 remaining-model segment '+unit_id,
        lease_seconds=2400, shutdown_reserve_seconds=150, max_total_wall_seconds=105600)
    if validate_policy(policy):
        raise ValueError('Invalid resource policy')
    marker = 'for name,ref in OVERLAY.items():'
    if code.count(marker) != 1:
        raise ValueError('Bootstrap overlay insertion differs')
    code = code.replace(marker, 'OVERLAY.update('+repr(overlay)+')\n'+marker, 1)
    setup_line=" python=prepare(candidates[0].parent,runtime,'008c68fb8cbf2ba08c103d5770bafb1138259768b409dcbe286d4e78fa192c0c',SPEC)"
    if code.count(setup_line) != 1:
        raise ValueError('Bootstrap environment setup changed')
    bounded_setup=''' setup_limit=420-(time.monotonic()-started)-30
 assert setup_limit>0,'No setup lease remains'
 setup_code="from pathlib import Path; import json,sys; from research.kaggle_adapter_20261024.environment import prepare; p=prepare(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],json.loads(sys.argv[4])); Path(sys.argv[5]).write_text(str(p))"
 setup_status=supervise([sys.executable,'-B','-c',setup_code,str(candidates[0].parent),str(runtime),'008c68fb8cbf2ba08c103d5770bafb1138259768b409dcbe286d4e78fa192c0c',json.dumps(SPEC),str(root/'PYTHON.txt')],root/'setup',cwd=base,env=dict(os.environ,PYTHONPATH=str(base)),seconds=setup_limit,grace=30)
 assert setup_status['returncode']==0 and not setup_status['timed_out'],'Bounded setup failed; no construction'
 python=Path((root/'PYTHON.txt').read_text())'''
    code = code.replace(setup_line,bounded_setup,1)
    code = code.replace('remaining=1800-(time.monotonic()-started)',
                        'remaining=420-(time.monotonic()-started)')
    begin = code.index(" for phase in ('continuous','restored'):")
    end = code.index('\nfinally:', begin)
    body = ''' unit_path=root/'UNIT.json'
 unit_path.write_text(json.dumps(SEGMENT_UNIT,indent=2))
 pin_path=root/'PREDECESSOR_PIN.json';pin_path.write_text(json.dumps(PREDECESSOR_PIN))
 previous=root/'PREDECESSOR.json'
 input_limit=420-(time.monotonic()-started)-30
 assert input_limit>0,'No input verification lease remains'
 input_code="from pathlib import Path; import json,sys; from research.b1_remaining_kaggle_20261025.predecessor_input import resolve; p=resolve(Path(sys.argv[1]),json.loads(Path(sys.argv[2]).read_text()),sys.argv[3],json.loads(Path(sys.argv[4]).read_text())); Path(sys.argv[5]).write_text(json.dumps(p))"
 input_status=supervise([str(python),'-B','-c',input_code,'/kaggle/input',str(unit_path),SEGMENT_RUNTIME_REVISION,str(pin_path),str(previous)],root/'input-verification',cwd=base,env=env,seconds=input_limit,grace=30)
 assert input_status['returncode']==0 and not input_status['timed_out'],'Bounded input verification failed; no construction'
 predecessor=json.loads(previous.read_text())
 # No construction after setup consumed the reserved child/archive/release envelope.
 assert time.monotonic()-started < 420,'Setup exceeded lease allocation; no model construction'
 child=root/'child'
 argv=[str(python),'-B','-m','research.b1_remaining_kaggle_20261025.segment_entry',
       '--dataset',str(dataset),'--output',str(child/'result'),'--unit',str(unit_path),
       '--runtime-revision',SEGMENT_RUNTIME_REVISION,'--seconds','1800','--reserve','30']
 if predecessor is not None:
  argv+=['--predecessor',str(previous)]
 status=supervise(argv,child,cwd=base,env=env,seconds=1800,grace=30)
 archive_code="from pathlib import Path; import json,sys; from research.b1_exposure_screen_20261025.supervisor import archive_closed; r=archive_closed(Path(sys.argv[1]),Path(sys.argv[2])); Path(sys.argv[3]).write_text(json.dumps(r,indent=2))"
 archive_status=supervise([str(python),'-B','-c',archive_code,str(child),str(root/'RESULTS.tar'),str(root/'ARCHIVE.json')],root/'archive-operation',cwd=base,env=env,seconds=90,grace=30)
 assert archive_status['returncode']==0 and not archive_status['timed_out'],'Bounded archive failed; preserve partial output, no replay'
 assert time.monotonic()-started < 2370,'Lease release reserve exhausted; result not admitted'
 assert status['returncode']==0 and not status['timed_out'],'Segment failed; no replay'
 terminal=json.loads((child/'result/TERMINAL.json').read_text())
 assert terminal['status']=='UNIT_LOCAL_COMPLETE_PENDING_PROVIDER','Partial/paused unit cannot advance'
 print(json.dumps(terminal))
'''
    code = (code[:begin]+' SEGMENT_UNIT='+repr(unit)+'\n SEGMENT_RUNTIME_REVISION='+repr(revision)
            +'\n PREDECESSOR_PIN='+repr(pin)+'\n'+body+code[end:])
    for name in ('qual', 'source', 'runtime', 'data'):
        code = code.replace('b1_remaining_'+name+'001', f'b1_segment003_{index:03d}_{name}')
    ast.parse(code)
    nb['cells'] = [dict(cell_type='code', execution_count=None, metadata={}, outputs=[],
                        source=code.splitlines(True))]
    destination.mkdir(parents=True, exist_ok=False)
    path = destination/'notebook.ipynb'
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(nb, stream, ensure_ascii=False, indent=1)
    result = dict(status='SEGMENT003_PREPARED_NOT_ADMITTED', index=index, unit=unit,
        notebook_sha256=sha(path), bootstrap_sha256=BASE_SHA, renderer_sha256=sha(Path(__file__)),
        overlay={k:v['sha256'] for k,v in overlay.items()}, runtime_revision_sha256=revision,
        timing=TIMING, timing_measured=False, predecessor=pin, resource_policy=policy,
        provider_submission_allowed=False, formal_result=False, automatic_replay=False)
    atomic(destination/'BINDING.json', result)
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--unit',required=True);parser.add_argument('--destination',required=True)
    parser.add_argument('--predecessor-receipt');parser.add_argument('--capsule')
    parser.add_argument('--controller')
    args=parser.parse_args()
    result=prepare(args.unit,args.destination,predecessor_receipt=args.predecessor_receipt,
                   capsule=args.capsule,controller=args.controller)
    print(json.dumps({k:result[k] for k in ('status','index','notebook_sha256','runtime_revision_sha256')}))


if __name__ == '__main__':main()
