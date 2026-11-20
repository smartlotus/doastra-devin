"""Explicit continuation for provider reads only, with the original frozen binding."""
from pathlib import Path
from research.pusht_act_pool_20261021.portable_unit.manifest import read,sha,atomic
from .final_readback import verify,terminal


def original_closed(b,binding_path,ticket_path,observe):
    run=Path(b['run_dir']);private=Path(b['private_dir']);owned=read(run/'BINDING.json')
    expected=dict(owner_thread=b['owner_thread'],run_id=b['scientific_task_id'],alias=b['alias'],
                  contract_sha256=sha(binding_path),ticket_sha256=sha(ticket_path))
    if any(owned.get(k)!=v for k,v in expected.items()):raise ValueError('Original allocation binding differs')
    guard=read(run/'guard/OWNER.json');started=read(run/'guard/CONTROLLER_STARTED.json')
    ended=read(run/'guard/CONTROLLER_EXIT.json');finished=read(run/'guard/FINAL.json')
    if (started.get('guard')!=guard or ended.get('child')!=started.get('child')
            or ended.get('stdout_closed') is not True or type(ended.get('exit_code')) is not int
            or finished.get('status')!='LOCAL_CONTROLLER_AND_CLOSEOUT_RECORDED'):
        raise ValueError('Original controller has no confirmed terminal state')
    for identity in (guard,started['child']):
        if observe(identity)['status'] not in ('ABSENT','IDENTITY_MISMATCH'):
            raise ValueError('Original controller or guard may still own readback')
    final=read(run/'REMOTE_FINAL.json');release=read(run/'RELEASE_BEFORE_FINAL_READBACK.json')
    if not any(read(p)==release for p in run.glob('release_*/RESULT.json')):
        raise ValueError('Original exact-release receipt missing')
    terminal(b,owned,final,release,private)
    return owned,final,release


def run(binding_path,ticket_path):
    # No live_factory/setup, SDK client, inventory, kernel, acquire or closeout.
    from .host_plan import Plan,ROOT,direct_transport
    from research.act_time_mix_20261021.formal_v1.private_acl import exact
    from binding import load_module
    from scripts.colab_maintenance_20261021.runtime.lifecycle import process_observation
    from scripts.colab_maintenance_20261021.storage import readonly_drive
    b,_,c=Plan().validate(binding_path,ticket_path,require_access=False)
    owned,final,release=original_closed(b,binding_path,ticket_path,process_observation)
    private=Path(b['private_dir']);exact(private);exact(Path(b['access_path']).parent);exact(b['access_path'])
    producer=load_module(ROOT/'research/mx_formal_archive_20261024/access_producer.py','mx_readback_producer')
    session=direct_transport.plain_session()
    def api(path):
        return readonly_drive.create(ROOT/b['drive_transport_path'],b['original_drive_transport_sha256'],path,session=session)
    try:
        code=verify(ROOT,b,c,owned,final,release,Path(b['run_dir']),private,producer,api,exact,
                    'DIRECT' if direct_transport.route() is None else 'EXISTING_LOOPBACK_PROXY')
        if code==0:
            atomic(Path(b['run_dir'])/'FINAL_ACCEPTANCE.json',dict(read(Path(b['run_dir'])/'FORMAL_ACCEPTANCE.json'),
                   status=Plan.success_status,readback_only_continuation=True))
        return code
    finally:session.close()
