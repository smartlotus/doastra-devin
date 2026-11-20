"""Independent provider byte readback and exact cross-job diagnostic provenance."""
import hashlib
import math
from pathlib import Path
import tarfile
import time

from ..job_prepare004.entry_block import immutable, read, sha
from ..native_matrix001.contract import verify_diagnostic
from ..native_matrix001.evaluation_job import verify_full_diagnostic
from ..provider_persistence010.publisher import HashSink, TIER, LINE, PARENT
from research.pusht_formal_act_20261024.portable_unit.manifest import inside
from .contracts import provenance, MODELS


def fixture_guard(pipeline, publisher, allow_fixture):
    fixture = pipeline['fixture_only']
    store_fixture = getattr(publisher.store, 'fixture_only', False)
    if fixture:
        if allow_fixture is not True or store_fixture is not True:
            raise ValueError('Explicit CPU fixture pipeline, store and allowance required')
    elif allow_fixture or store_fixture:
        raise ValueError('CPU fixture objects cannot qualify production evidence')


def readback(path, proof, publisher, *, generation, pipeline, allow_fixture=False):
    fixture_guard(pipeline, publisher, allow_fixture)
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError('Regular locally restored provider object required')
    if type(proof.get('bytes')) is not int or not 0 < proof['bytes'] <= 512 * 1024 ** 2:
        raise ValueError('Original bounded result-archive cap required')
    expected = dict(tier=TIER, parent_id=PARENT, line=LINE, generation=generation,
        bytes=path.stat().st_size, sha256=sha(path), provider_persisted=True,
        independent_full_byte_sha256_readback=True, provider='GOOGLE_DRIVE_API')
    if (any(proof.get(key) != value for key, value in expected.items())
            or not isinstance(proof.get('file_id'), str) or not proof['file_id']
            or proof.get('provider_kind') == 'LOCAL_FILESYSTEM'
            or proof.get('tier_actual', TIER) != TIER):
        raise ValueError('Exact original provider identity/full-byte receipt required')
    sink = HashSink()
    if time.time() + 300 + 900 > publisher.deadline:
        raise TimeoutError('Complete independent readback must preserve900 closeout')
    with publisher.operation(closeout=False):
        count = publisher.store.api.verify_bytes(proof['file_id'], proof['sha256'], proof['bytes'], sink)
    if (count != proof['bytes'] or sink.count != proof['bytes'] or sink.digest.hexdigest() != proof['sha256']
            or sha(path) != proof['sha256']):
        raise ValueError('Independent full provider byte readback differs')
    return proof


def member(archive, name, path):
    with tarfile.open(archive) as stream:
        hits = [row for row in stream.getmembers() if row.name == name]
        if len(hits) != 1 or not hits[0].isfile() or hits[0].size != Path(path).stat().st_size:
            raise ValueError('Exact unique archive member required: ' + name)
        with stream.extractfile(hits[0]) as source:
            if hashlib.file_digest(source, 'sha256').hexdigest() != sha(path):
                raise ValueError('Archive member bytes differ: ' + name)


def diagnostic_reference(base, job, model_id, original_ref):
    """Decorate only a published archive, keeping original native ref layout."""
    base = Path(base)
    return dict(original_ref, schema='doastra.b1.phased011.diagnostic_ref.v1',
        pipeline_id=job['pipeline']['pipeline_id'], producer_job_id=job['job_id'],
        model_id=model_id, inference_seed=job['diagnostics'][model_id]['inference_seed'],
        provenance_sha256=sha(base / 'DIAGNOSTIC_PROVENANCE.json'), fixture_only=job['fixture_only'])


def verify_product(base, ref, producer_job, publisher, *, allow_fixture=False):
    base = Path(base).resolve()
    pipeline = producer_job['pipeline']
    model_id = ref['model_id']
    expected = provenance(producer_job, model_id)
    if (ref.get('schema') != 'doastra.b1.phased011.diagnostic_ref.v1'
            or ref.get('pipeline_id') != pipeline['pipeline_id']
            or ref.get('producer_job_id') != producer_job['job_id']
            or ref.get('inference_seed') != expected['inference_seed']
            or ref.get('fixture_only') is not producer_job['fixture_only']
            or ref.get('provider_persisted') is not True):
        raise ValueError('Exact producer pipeline/job/model/seed reference required')
    prov = base / 'DIAGNOSTIC_PROVENANCE.json'
    if sha(prov) != ref['provenance_sha256'] or read(prov) != expected:
        raise ValueError('Original model/checkpoint/teacher/source/seed provenance differs')
    archive = inside(base, ref['archive_path'])
    proof_path = base / 'model_offline16/PROVIDER_RECEIPT.json'
    if sha(proof_path) != ref['provider_receipt_sha256']:
        raise ValueError('Original diagnostic provider receipt identity differs')
    readback(archive, read(proof_path), publisher,
        generation='b1eval_' + producer_job['job_id'] + '_offline_' + model_id,
        pipeline=pipeline, allow_fixture=allow_fixture)
    matrix = producer_job['matrix_blueprint'].copy()
    matrix['offline16'] = dict(matrix['offline16'], **{model_id: ref})
    verify_diagnostic(base, matrix, model_id)
    verify_full_diagnostic(base, ref)
    for name in ('DIAGNOSTIC_PROVENANCE.json', 'DIAGNOSTIC_DISPATCH.json',
                 'DIAGNOSTIC_WORKER_RESULT.json', 'DIAGNOSTIC_FINISHED.json'):
        member(archive, name, base / name)
    dispatch = read(base / 'DIAGNOSTIC_DISPATCH.json')
    terminal = read(base / 'DIAGNOSTIC_WORKER_RESULT.json')
    finished = read(base / 'DIAGNOSTIC_FINISHED.json')
    if (any(dispatch.get(k) != v for k, v in dict(job_id=producer_job['job_id'],
            pipeline_id=pipeline['pipeline_id'], model_id=model_id, max_attempted_queries=16,
            inference_seed=expected['inference_seed']).items())
            or any(terminal.get(k) != v for k, v in dict(job_id=producer_job['job_id'],
                pipeline_id=pipeline['pipeline_id'], model_id=model_id, inference_seed=expected['inference_seed'],
                status='OFFLINE16_COMPLETE', attempted_queries=16, native_calls=0, optimizer_updates=0).items())
            or terminal.get('error') is not None or finished.get('exit_code') != 0
            or finished.get('error') is not None or finished.get('job_id') != producer_job['job_id']
            or finished.get('model_id') != model_id):
        raise ValueError('Exact successful supervised producer diagnostic terminal required')
    opened = read(base / 'model_offline16/OPENED.json')
    model = expected['model']
    for key, value in dict(root=944001, frames=list(range(16)), model_id=model_id,
            model_sha256=model['model_sha256'], stats_sha256=model['shared_stats_sha256'],
            contract_sha256=expected['teacher_contract_sha256']).items():
        if opened.get(key) != value:
            raise ValueError('Original diagnostic OPENED binding differs')
    for index in range(16):
        started = read(base / ('model_offline16/FRAME_%02d_STARTED.json' % index))
        row = read(base / ('model_offline16/FRAME_%02d_RESULT.json' % index))
        if (started.get('frame') != index or started.get('model_sha256') != model['model_sha256']
                or row.get('frame') != index or row.get('generated_H16_chunks') != 1):
            raise ValueError('All16 exact started/result frame bindings required')
    return ref


def continuation_reference(directory, job):
    directory = Path(directory)
    return dict(schema='doastra.b1.phased011.continuation_ref.v1',
        pipeline_id=job['pipeline']['pipeline_id'], producer_job_id=job['job_id'],
        phase_index=job['phase_index'], archive_path='closeout/FULL_RESULT.tar',
        provider_receipt_sha256=sha(directory / 'JOB_CLOSEOUT_PROVIDER.json'),
        result_sha256=sha(directory / 'JOB_FINISHED.json'), fixture_only=job['fixture_only'])


def verify_continuation(directory, ref, job, publisher, *, allow_fixture=False):
    directory = Path(directory).resolve()
    pipeline = job['pipeline']
    if (ref.get('schema') != 'doastra.b1.phased011.continuation_ref.v1'
            or ref.get('pipeline_id') != pipeline['pipeline_id']
            or ref.get('producer_job_id') != job['job_id']
            or ref.get('phase_index') != job['phase_index']
            or ref.get('fixture_only') is not job['fixture_only']):
        raise ValueError('Exact prior phase continuation required')
    proof = directory / 'JOB_CLOSEOUT_PROVIDER.json'
    if sha(proof) != ref['provider_receipt_sha256'] or sha(directory / 'JOB_FINISHED.json') != ref['result_sha256']:
        raise ValueError('Original phase closeout identity differs')
    archive = inside(directory, ref['archive_path'])
    readback(archive, read(proof), publisher, generation='b1eval_' + job['job_id'] + '_job_closeout',
             pipeline=pipeline, allow_fixture=allow_fixture)
    member(archive, 'JOB_FINISHED.json', directory / 'JOB_FINISHED.json')
    member(archive, 'JOB.json', directory / 'JOB.json')
    member(archive, 'STAGING.json', directory / 'STAGING.json')
    if read(directory / 'JOB.json') != job:
        raise ValueError('Original frozen phase job differs')
    if sha(directory / 'STAGING.json') != job['staging_sha256']:
        raise ValueError('Producer interpreter/environment/input staging differs')
    result = read(directory / 'JOB_FINISHED.json')
    if (result.get('schema') != 'doastra.b1.phased011.phase_result.v1'
            or result.get('job_id') != job['job_id'] or result.get('pipeline_id') != pipeline['pipeline_id']
            or result.get('phase_index') != job['phase_index'] or result.get('phase_kind') != job['phase_kind']
            or result.get('status') != 'COMPLETE' or result.get('error') is not None
            or result.get('fixture_only') is not job['fixture_only']):
        raise ValueError('Prior phase incomplete/unknown; no replay or continuation')
    elapsed = result.get('elapsed_seconds')
    if (type(elapsed) not in (int, float) or not math.isfinite(elapsed) or not 0 <= elapsed <= 2400
            or result.get('optimizer_updates') != 0 or result.get('confirmation_cells_opened') != 0
            or result.get('scientific_matrix_complete') is not False):
        raise ValueError('Finite observed phase cost and original scientific limits required')
    if job['phase_kind'] == 'diagnostic':
        if (result.get('diagnostic_attempts') != job['identities']
                or set(result.get('diagnostic_refs', {})) != set(job['identities'])
                or result.get('native_outcomes') != []):
            raise ValueError('Prior diagnostic phase assignment differs')
    else:
        rows = result.get('native_outcomes', [])
        if (result.get('diagnostic_attempts') != [] or result.get('diagnostic_refs') != {}
                or [r['case_id'] for r in rows] != job['identities']
                or any(r.get('status') != 'VALID' or r.get('reserved_native_seconds') != 250 for r in rows)):
            raise ValueError('Prior native phase incomplete/unknown; no successor')
    return result
