"""Read an already published archive after release; no compute or allocation API."""
from contextlib import contextmanager
from pathlib import Path
from research.pusht_act_pool_20261021.portable_unit.manifest import read,atomic
from research.act_time_mix_20261021.formal_v1.output_transport import validate,read_final
from .post_release import ReadbackBoundary,ReadbackPaused
from research.act_time_mix_20261021.formal_v1.archive_acceptance import EvidenceSink,accept
from research.act_time_mix_20261021.formal_v1.inputs import asset


@contextmanager
def exclusive(path):
    """OS-held local readback lock, released on exit without deleting history."""
    import msvcrt
    with Path(path).open('a+b') as lock:
        if lock.tell()==0:lock.write(b'0');lock.flush()
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:yield
        finally:lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)


def terminal(b,owned,final,released,private):
    context=dict(endpoint=owned['endpoint'],notebook_uuid=owned['notebook_uuid'],
                 contract_sha256=b['contract_sha256'],owner_thread=b['owner_thread'])
    if any(final.get(k)!=v for k,v in context.items()):raise ValueError('Foreign terminal archive')
    if (released.get('status')!='RELEASE_CONFIRMED'
            or any(released.get(k)!=context[k] for k in ('endpoint','notebook_uuid'))):
        raise ValueError('Exact release proof required')
    if final.get('terminal_provider_commit') is not True or final.get('archive_closed_before_publication') is not True:
        raise ValueError('Complete immutable publication required')
    ended=final.get('child_exit')
    if ended is not None:
        owner=read(private/'closed_HOST_OWNER.json');exit_receipt=read(private/'closed_HOST_JOB_EXIT.json')
        if (exit_receipt!=ended or owner.get('owner')!=ended.get('child') or ended.get('stdout_closed') is not True
                or any(owner.get(k)!=context[k] for k in ('endpoint','notebook_uuid'))
                or type(ended['child'].get('start_ticks')) is not int or not ended['child'].get('boot_id')):
            raise ValueError('Independent child exit proof differs')
    elif final.get('scientific_child_started') is not False:raise ValueError('Scientific child exit unknown')
    validate(final['provider'])
    return context


def verify(root,b,c,owned,final,released,run,private,producer,api_for_path,acl,route_mode):
    root=Path(root);run=Path(run);private=Path(private)
    context=terminal(b,owned,final,released,private)
    with exclusive(private/'READBACK.lock'):
        if (run/'FORMAL_ACCEPTANCE.json').exists():raise FileExistsError('Already accepted; do not repeat archive readback')
        attempts=sorted(run.glob('readback_*'))
        attempt=run/f'readback_{len(attempts)+1:04}';attempt.mkdir()
        atomic(attempt/'INTENT.json',dict(context=context,release=released,provider=final['provider'],compute_calls=0))
        try:
            directory=private/'post_release'
            boundary=ReadbackBoundary(root,read(b['registration_path']),b['access_path'],directory,released,context,
                final['provider'],producer,api_for_path,acl,minimum=b['post_release_readback']['minimum'],
                object_seconds=b['post_release_readback']['object_seconds'],save_reserve=b['job']['save_reserve_seconds'],
                route_mode=route_mode,stop_path=run/'STOP',resume=directory.exists())
            sink=EvidenceSink(b['host_evidence_memory_limit_bytes'])
            proof=read_final(final['provider'],boundary.api,boundary,sink)
            atomic(attempt/'FULL_READBACK.json',proof)
            ended=final.get('child_exit');result=final.get('result',{})
            if not ended or ended.get('exit_code')!=0 or result.get('actual_optimizer_updates')!=500:
                atomic(attempt/'RESULT.json',dict(status='FAILURE_ARCHIVE_VERIFIED_FORMAL_INCOMPLETE',compute_calls=0))
                return 2
            actual=accept(sink.finish(),c,final,expected_data_provider=read(asset(Path(b['local_package_root']),c['data_provider']))
                          if c.get('data_materialization')=='CLOUD_VERIFIED_INPUTS' else None)
            atomic(run/'FORMAL_ACCEPTANCE.json',dict(actual,status='MX_FORMAL_SHARDS_VERIFIED_RELEASED',
                provider=final['provider'],release=released,**context,post_release_readback=proof))
            atomic(attempt/'RESULT.json',dict(status='FORMAL_ARCHIVE_ACCEPTED',compute_calls=0))
            return 0
        except ReadbackPaused:
            atomic(attempt/'RESULT.json',dict(status='POST_RELEASE_READBACK_PAUSED',compute_calls=0))
            return 3
        except Exception as exc:
            atomic(attempt/'RESULT.json',dict(status='READBACK_FAILED_OR_UNKNOWN',error_type=type(exc).__name__,compute_calls=0))
            raise
