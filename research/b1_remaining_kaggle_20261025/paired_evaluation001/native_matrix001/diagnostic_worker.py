"""Supervised child of evaluation_job, never a standalone GPU allocation."""
import argparse
from pathlib import Path
import time
from .contract import read, sha
from .execution import immutable


def main(base):
    from .evaluation_job import validate_job, verify_reservation
    from .model_diagnostics import diagnose, inputs
    from .deployment_binding import verify_deployment
    from research.b1_cloud_eval_20261021.adapter import FreshStudent, verify_package
    from research.b1_formal30_20261024.runtime import create, prepare_child, verify_integration_sources
    from .worker import install_signal_handlers
    base = Path(base).resolve(); dispatch = read(base/'DIAGNOSTIC_DISPATCH.json')
    directory = Path(dispatch['job_directory']).resolve()
    job = read(directory/'JOB.json'); validate_job(job, read(directory/'REGISTRATION.json'))
    verify_reservation(directory)
    started = read(directory/'JOB_STARTED.json')
    if (dispatch['job_id'] != job['job_id'] or started['job_id'] != job['job_id'] or
            dispatch['deadline_epoch'] != started['deadline_epoch']):
        raise ValueError('Exact reserved evaluation job required')
    model_id = dispatch['model_id']; spec = job['diagnostics'][model_id]
    if dispatch['reserved_seconds'] != spec['reserved_seconds'] or dispatch['max_attempted_queries'] != 16:
        raise ValueError('Child reservation differs')
    # A second child invocation is never allowed, even if the first failed before
    # its first query. Supervisor uncertainty cannot refund a reservation.
    immutable(base/'DIAGNOSTIC_CHILD_STARTED.json',dict(job_id=job['job_id'],model_id=model_id))
    clock_start = time.monotonic(); error = None
    try:
        install_signal_handlers()
        def tick():
            if (directory/'STOP').exists() or (base/'STOP').exists(): raise RuntimeError('STOP_NO_REPLAY')
            if (time.monotonic()-clock_start >= spec['reserved_seconds'] or
                    time.time() >= dispatch['deadline_epoch']-job['budget']['closeout_seconds']):
                raise TimeoutError('Bounded diagnostic job deadline')
        tick()
        matrix = job['matrix_blueprint']; expected = matrix['models'][model_id]
        package = base/'deployment'; inference = base/'first_inference'
        outer = verify_deployment(package, matrix, expected)
        verify_integration_sources(package, outer)
        verify_package(inference,expected,package/'native_source/lab/src/manipulation_lab/env.py')
        if read(inference/'TRAINING_CONTRACT.json')['checkpoint_sha256'] != matrix['checkpoint_sha256'][model_id]:
            raise ValueError('Original model checkpoint differs')
        teacher = base/'offline_inputs/OFFLINE_TEACHER_PREFIX_CONTRACT.json'
        inputs(base/'offline_inputs',teacher)
        _, boundary = create(package,outer); prepare_child(boundary);tick()
        student = FreshStudent(inference,expected,package/'native_source/lab/src/manipulation_lab/env.py',device='cuda')
        student.model_module.seed_all(spec['inference_seed'])
        class CheckedBoundary:
            def ensure(self):
                tick();boundary.ensure();tick()
        diagnose(base/'offline_inputs',teacher,base/'model_offline16',student,
                 model_sha256=expected['model_sha256'],stats_sha256=expected['shared_stats_sha256'],
                 boundary=CheckedBoundary())
    except Exception as exc:
        error = dict(type=type(exc).__name__,message=str(exc))
    finally:
        attempted = len(list((base/'model_offline16').glob('FRAME_*_STARTED.json')))
        immutable(base/'DIAGNOSTIC_WORKER_RESULT.json',dict(job_id=job['job_id'],model_id=model_id,
                  status='OFFLINE16_COMPLETE' if error is None else 'UNKNOWN_NO_REPLAY',error=error,
                  attempted_queries=attempted,elapsed_seconds=time.monotonic()-clock_start,
                  native_calls=0,optimizer_updates=0))
    return 0 if error is None else 2


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--base',required=True)
    raise SystemExit(main(parser.parse_args().base))
