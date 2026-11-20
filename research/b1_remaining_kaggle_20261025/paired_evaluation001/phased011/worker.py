"""New phase diagnostic child; original diagnostic mathematics unchanged."""
import argparse
from pathlib import Path
import time

from ..job_prepare004.entry_block import immutable, read, sha
from .contracts import validate_phase, provenance, verify_sources


def main(base):
    base = Path(base).resolve()
    dispatch = read(base / 'DIAGNOSTIC_DISPATCH.json')
    directory = Path(dispatch['job_directory']).resolve()
    job = read(directory / 'JOB.json')
    validate_phase(job, read(directory / 'REGISTRATION.json'))
    # Production remains blocked even if this child is invoked directly.
    if job['budget']['status'] != 'ADMITTED':
        raise RuntimeError('NOT_ADMITTED: phase worker cannot bypass missing VM budget qualification')
    if job['fixture_only'] or job['phase_kind'] != 'diagnostic':
        raise ValueError('Actual diagnostic phase child only')
    from ..native_matrix001.evaluation_job import verify_reservation
    from ..native_matrix001.model_diagnostics import diagnose, inputs
    from ..native_matrix001.deployment_binding import verify_deployment
    from ..native_matrix001.worker import install_signal_handlers
    from research.b1_cloud_eval_20261021.adapter import FreshStudent, verify_package
    from research.b1_formal30_20261024.runtime import create, prepare_child, verify_integration_sources
    verify_reservation(directory)
    staging = read(directory / 'STAGING.json')
    if sha(directory / 'STAGING.json') != job['staging_sha256']:
        raise ValueError('Prepared phase staging differs')
    verify_sources(staging['phase_code_root'], job['pipeline']['sources'])
    started = read(directory / 'JOB_STARTED.json')
    model_id = dispatch['model_id']
    spec = job['diagnostics'][model_id]
    if (dispatch['job_id'] != job['job_id'] or dispatch['pipeline_id'] != job['pipeline']['pipeline_id']
            or started['job_id'] != job['job_id'] or dispatch['deadline_epoch'] != started['deadline_epoch']
            or dispatch['reserved_seconds'] != spec['reserved_seconds'] or dispatch['max_attempted_queries'] != 16
            or dispatch['inference_seed'] != spec['inference_seed']
            or read(base / 'DIAGNOSTIC_PROVENANCE.json') != provenance(job, model_id)):
        raise ValueError('Exact reserved diagnostic producer required')
    immutable(base / 'DIAGNOSTIC_CHILD_STARTED.json', dict(job_id=job['job_id'], model_id=model_id))
    clock_start, error = time.monotonic(), None
    try:
        install_signal_handlers()
        def tick():
            if (directory / 'STOP').exists() or (base / 'STOP').exists():
                raise RuntimeError('STOP_NO_REPLAY')
            if time.monotonic() - clock_start >= spec['reserved_seconds'] or time.time() >= dispatch['deadline_epoch'] - 900:
                raise TimeoutError('Original child and900 closeout bounds')
        tick()
        matrix, package, inference = job['matrix_blueprint'], base / 'deployment', base / 'first_inference'
        model = matrix['models'][model_id]
        outer = verify_deployment(package, matrix, model)
        verify_integration_sources(package, outer)
        verify_package(inference, model, package / 'native_source/lab/src/manipulation_lab/env.py')
        if read(inference / 'TRAINING_CONTRACT.json')['checkpoint_sha256'] != matrix['checkpoint_sha256'][model_id]:
            raise ValueError('Original checkpoint identity differs')
        teacher = base / 'offline_inputs/OFFLINE_TEACHER_PREFIX_CONTRACT.json'
        inputs(base / 'offline_inputs', teacher)
        _, boundary = create(package, outer)
        prepare_child(boundary)
        tick()
        student = FreshStudent(inference, model, package / 'native_source/lab/src/manipulation_lab/env.py', device='cuda')
        student.model_module.seed_all(spec['inference_seed'])
        class CheckedBoundary:
            def ensure(self):
                tick(); boundary.ensure(); tick()
        diagnose(base / 'offline_inputs', teacher, base / 'model_offline16', student,
                 model_sha256=model['model_sha256'], stats_sha256=model['shared_stats_sha256'], boundary=CheckedBoundary())
    except Exception as exc:
        error = dict(type=type(exc).__name__, message=str(exc))
    finally:
        immutable(base / 'DIAGNOSTIC_WORKER_RESULT.json', dict(job_id=job['job_id'],
            pipeline_id=job['pipeline']['pipeline_id'], model_id=model_id, inference_seed=spec['inference_seed'],
            status='OFFLINE16_COMPLETE' if error is None else 'UNKNOWN_NO_REPLAY', error=error,
            attempted_queries=len(list((base / 'model_offline16').glob('FRAME_*_STARTED.json'))),
            elapsed_seconds=time.monotonic() - clock_start, native_calls=0, optimizer_updates=0))
    return 0 if error is None else 2


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', required=True)
    raise SystemExit(main(parser.parse_args().base))
