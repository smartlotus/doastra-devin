"""Resume the same never-submitted preparation after an internal preflight stop."""
from pathlib import Path
from datetime import datetime,timezone
from .predecessor_gate import verified
from .predecessor_input import bind
from .prepare_unit import ROOT,source_bundle
from .segment_controller import load,_mutation_lock
from .segment_schedule import build
from research.pusht_formal_act_20261024.portable_unit.manifest import read,sha,digest,atomic


def verify(campaign,index):
    campaign=Path(campaign);state=load(campaign/'controller.json');unit=campaign/f'unit{index:03d}'
    contract=read(ROOT/'.runtime/b1_remaining_kaggle_20261025/original_inputs001/cubeplace_contract.json')
    prefix=read(ROOT/'reports/b1_remaining_kaggle_20261025/COMPLETED_PREFIX_001.json')
    schedule=build(contract,prefix);expected=schedule['units'][index]
    binding=read(unit/'prepared/BINDING.json')
    if (index<=0 or state['next_index']!=index or digest(schedule)!=state['schedule_sha256']
            or binding['unit']!=expected or binding['index']!=index or expected['fresh_initialization']
            or binding['runtime_revision_sha256']!=source_bundle()[3]
            or state['runtime_revision_sha256']!=binding['runtime_revision_sha256']
            or sha(unit/'prepared/notebook.ipynb')!=binding['notebook_sha256']
            or (unit/'lifecycle').exists()
            or any(row['unit_id']==expected['id'] for row in state['provider_operations'])):
        raise ValueError('Existing preparation is not the exact unsubmitted successor')
    packet=read(unit/'predecessor_packet/PACKET.json');receipt=verified(unit/'predecessor_packet',unit/'predecessor_operation')
    previous=campaign/f'unit{index-1:03d}'/'export';prior=read(previous/'B1_PREDECESSOR_ACCEPTANCE.json')
    pin=bind(previous/'B1_PREDECESSOR_ACCEPTANCE.json',previous/'state.pt',expected,binding['runtime_revision_sha256'])
    committed=state['committed_units'][-1]
    if (packet['successor_unit']!=expected or packet['predecessor']!=binding['predecessor']
            or packet['runtime_revision_sha256']!=binding['runtime_revision_sha256']
            or pin['source_acceptance_sha256']!=binding['predecessor']['receipt_sha256']
            or pin['capsule_sha256']!=binding['predecessor']['capsule_sha256']
            or prior['provider']!=binding['predecessor']['provider']
            or digest(prior)!=committed['receipt_sha256'] or prior['archive_sha256']!=committed['archive_sha256']
            or packet['files']['state.pt']['sha256']!=sha(previous/'state.pt')
            or packet['files']['B1_PREDECESSOR_ACCEPTANCE.json']['sha256']!=sha(previous/'B1_PREDECESSOR_ACCEPTANCE.json')):
        raise ValueError('Prepared successor does not bind the actual committed predecessor')
    return receipt


def resume(campaign,expected_sha):
    import psutil
    campaign=Path(campaign);controller=campaign/'controller.json';state=load(controller);index=state['next_index']
    unit=campaign/f'unit{index:03d}';record=read(unit/'INTERNAL_PREFLIGHT_STOP.json')
    if (sha(controller)!=expected_sha or state!=record['controller_snapshot']
            or record.get('reason')!='INTERNAL_PREDECESSOR_READBACK_GATE_REPAIR'
            or record.get('user_stop') is not False or not state['stop_requested']
            or read(unit/'UNIT_RESULT.json').get('status')!='STOP_REQUESTED_NO_SUBMISSION'):
        raise ValueError('Exact internal preflight stop required')
    pids=record['owner_pids']
    if not pids or any(type(pid) is not int or pid<=0 or psutil.pid_exists(pid) for pid in pids):
        raise ValueError('All prior owners must have exited')
    evidence=verify(campaign,index)
    with _mutation_lock(controller):
        if load(controller)!=state or (campaign/'STOP').exists():raise ValueError('User STOP/controller changed')
        if any(psutil.pid_exists(pid) for pid in pids):raise ValueError('Prior owner returned')
        journal=dict(schema='b1.prepared-resume.v1',stopped_state=state,internal_stop_sha256=sha(unit/'INTERNAL_PREFLIGHT_STOP.json'),
            readback_sha256=digest(evidence),notebook_sha256=sha(unit/'prepared/notebook.ipynb'),
            authorization='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016',provider_submitted=False,
            observed_utc=datetime.now(timezone.utc).isoformat())
        path=unit/'PREPARED_RESUME.json'
        if path.exists():
            prior=read(path)
            if any(prior.get(k)!=v for k,v in journal.items() if k!='observed_utc'):
                raise ValueError('Existing prepared recovery differs')
            journal=prior
        else:atomic(path,journal)
        restored=dict(state,stop_requested=False,status='READY_FOR_NEXT_SEGMENT',
            prepared_recovery_events=state.get('prepared_recovery_events',[])+[digest(journal)])
        atomic(controller,restored,replace=True)
    return restored


def main():
    import argparse,json
    parser=argparse.ArgumentParser(description='Resume exact B1 preparation after internal preflight repair')
    parser.add_argument('--campaign',required=True)
    parser.add_argument('--expected-controller-sha',required=True)
    args=parser.parse_args()
    canonical=ROOT/'.runtime/b1_remaining_kaggle_20261025/formal_batch001'
    if Path(args.campaign).resolve()!=canonical.resolve():
        parser.error('Canonical B1 campaign required')
    state=resume(canonical,args.expected_controller_sha)
    print(json.dumps(dict(status=state['status'],next_index=state['next_index'],provider_submitted=False)))


if __name__=='__main__':main()
