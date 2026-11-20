"""Read exact frozen Pi0 run evidence; never run a model or contact a provider."""
import argparse
import csv
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import time

CONTRACT_SHA = '822d0732d1b0a94cd4351cc9e8ec3119df6f1e9908ea5bfded6782d9997eb648'
ANALYSIS_SHA = 'f5b48fdbf6be1a99a38ef128d420ffd3cf66dd81d9d8f2f48d6329408ca28ecd'
ENDPOINTS = ('official_Base_common_stats', 'adapted_final250_common_stats')
CONDITIONS = ('home', 'target_x_p030')
STATES = ('VALID_SUCCESS', 'VALID_FAILURE', 'INVALID', 'UNKNOWN', 'NOT_RUN', 'RUNNING')
ROOTS = list(range(2036306000, 2036306006))
FLOOR = 3 * 1024**3
OUTPUT_CAP = 200 * 1024
IDENTITY_KEYS = ('scientific_contract_sha256', 'data_manifest_sha256', 'stats_sha256',
                 'base_sha256', 'source_sha256', 'recipe_sha256', 'tokenizer_sha256', 'config_sha256')


def check(ok, message):
    if not ok:
        raise ValueError(message)


def encoded(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def safe(path):
    path = Path(os.path.abspath(path))
    for p in (path, *path.parents):
        if p.exists() or p.is_symlink():
            s = p.lstat()
            check(not stat.S_ISLNK(s.st_mode) and not getattr(s, 'st_file_attributes', 0) & 1024, 'Link/reparse point refused')
    return path


def inside(root, name):
    check(isinstance(name, str) and 0 < len(name) < 512 and not re.search(r'[\\:\x00-\x1f]', name), 'Unsafe relative evidence path')
    parts = name.split('/')
    check(all(p not in ('', '.', '..') and p == p.rstrip(' .') for p in parts), 'Unsafe evidence components')
    check(not any(re.search(r'private|access|secret|token|credential|password|^\.env|^\.ssh|^\.git', p, re.I) for p in parts), 'Credential path refused')
    path = safe(root / name)
    check(path.is_relative_to(root), 'Evidence outside formal run')
    return path


class Reader:
    def __init__(self, root, cap):
        check(type(cap) is int and cap > 0, 'Explicit positive input byte cap required')
        self.root, self.remaining = safe(root), cap

    def read(self, name, *, as_json=True, expected_sha=None):
        p = inside(self.root, name)
        h, size, blocks = hashlib.sha256(), 0, []
        with p.open('rb') as f:
            while True:
                block = f.read(min(65536, self.remaining + 1))
                if not block:
                    break
                size += len(block); self.remaining -= len(block)
                check(self.remaining >= 0, 'Input byte budget exhausted')
                if as_json:
                    check(size <= 32*1024**2, 'JSON evidence exceeds 32 MiB')
                    blocks.append(block)
                h.update(block)
        digest = h.hexdigest()
        check(expected_sha is None or digest == expected_sha, 'Evidence hash mismatch: ' + name)
        ref = dict(path=name, sha256=digest, bytes=size)
        if not as_json:
            return None, ref
        obj = json.loads(b''.join(blocks), parse_constant=lambda x: (_ for _ in ()).throw(ValueError('Nonfinite JSON')))
        check(isinstance(obj, dict), 'Evidence must be JSON object')
        return obj, ref


def read_external(path, expected_sha=None):
    p = safe(path)
    return Reader(p.parent, 32*1024**2).read(p.name, expected_sha=expected_sha)


def identity_check(identity, contract, contract_sha):
    check(isinstance(identity, dict) and set(identity) == set(IDENTITY_KEYS), 'Exact original identity keys required')
    check(all(isinstance(v, str) and re.fullmatch('[a-f0-9]{64}', v) for v in identity.values()), 'Invalid identity hash')
    check(identity['scientific_contract_sha256'] == contract_sha == CONTRACT_SHA, 'Frozen scientific004 contract differs')
    check(identity['base_sha256'] == contract['model']['base_sha256'], 'Base identity differs')
    check(identity['recipe_sha256'] == hashlib.sha256(encoded(contract['training'])).hexdigest(), 'Training recipe differs')
    check(contract['evaluation']['development_roots_proposed'] == ROOTS, 'Original roots differ')


def observe(reader, spec, unit, identity, now):
    """Read a hash-pinned observation supplied by the sole controller, not a marker."""
    obj, ref = reader.read(spec['path'], expected_sha=spec['sha256'])
    check(obj.get('schema') == 'pi0.controller.process_observation.v1', 'Unsupported observation schema')
    check(obj.get('identity') == identity and obj.get('unit_directory') == unit, 'Observation identity differs')
    authority = obj.get('authority', {})
    check(authority.get('kind') == 'PROVIDER_PROCESS_OBSERVATION' and all(authority.get(k) for k in ('instance_id', 'process_id', 'process_start_id', 'source_ref')), 'Authoritative process evidence required')
    source = authority['source_ref']
    check(isinstance(source, dict) and set(source) == {'path', 'sha256'}, 'Pinned provider observation source required')
    _, source_ref = reader.read(source['path'], as_json=False, expected_sha=source['sha256'])
    check(source_ref['bytes'] > 0, 'Empty process observation source')
    ref['source_ref'] = source_ref
    observed = obj.get('observed_epoch')
    check(type(observed) in (int, float) and math.isfinite(observed) and 0 <= now-observed <= 120, 'Observation stale/future')
    if obj.get('state') == 'RUNNING' and obj.get('process_alive') is True:
        return 'RUNNING', ref
    check(obj.get('state') == 'TERMINAL_INCOMPLETE' and obj.get('process_alive') is False, 'Unproven process disposition')
    return 'UNKNOWN', ref


def collect(request, *, scientific=False, now=None):
    """Return reporting data only. The caller owns identity trust and quiescence."""
    now = time.time() if now is None else now
    root = safe(request['formal_run'])
    check(root.is_dir(), 'Exact formal run directory required')
    contract, contract_ref = read_external(request['contract_path'], request['contract_sha256'])
    identity = request['identity']
    identity_check(identity, contract, contract_ref['sha256'])
    check(request['roots'] == ROOTS, 'Explicit original six roots required')
    reader = Reader(root, request['max_input_bytes'])
    observations = request.get('observations', {})
    check(isinstance(observations, dict), 'Observations must be exact unit mapping')
    legal_units = {f'{e}/{r}_{c}' for e in ENDPOINTS for r in ROOTS for c in CONDITIONS}
    check(set(observations) <= legal_units, 'Observation for unregistered unit')
    rows, original_rows = [], []
    for endpoint in ENDPOINTS:
        for cluster in ROOTS:
            for condition in CONDITIONS:
                unit = f'{endpoint}/{cluster}_{condition}'
                expected_identity = dict(identity, endpoint=endpoint)
                summary = dict(episode_id=unit, endpoint=endpoint, root=cluster, condition=condition,
                               status=None, evidence_state='EVIDENCE_INCOMPLETE', success=None,
                               result_ref=None, closed_ref=None, opened_ref=None, trace_ref=None, identity=expected_identity,
                               registered_inference_seed=cluster+1000000+7101, observed_inference_seed=None,
                               endpoint_weight_sha256=identity['base_sha256'] if endpoint == ENDPOINTS[0] else None,
                               weight_identity_basis='REGISTERED_OFFICIAL_BASE' if endpoint == ENDPOINTS[0] else 'ADAPTED_CHECKPOINT_NOT_VERIFIED',
                               termination_reason=None, controls_completed=None, physics_completed=None,
                               initial_fingerprint=None, recorded_wall_duration_seconds=None)
                directory = inside(root, unit)
                if not directory.exists():
                    check(unit not in observations, 'Observation for absent unit directory')
                    summary.update(status='NOT_RUN', evidence_state='UNIT_DIRECTORY_ABSENT')
                    original_rows.append(dict(endpoint=endpoint, root=cluster, condition=condition, status='NOT_RUN'))
                else:
                    result_path, closed_path = directory/'RESULT.json', directory/'CLOSED.json'
                    if result_path.is_file() and closed_path.is_file():
                        result, summary['result_ref'] = reader.read(unit+'/RESULT.json')
                        closed, summary['closed_ref'] = reader.read(unit+'/CLOSED.json')
                        check(closed.get('result_sha256') == summary['result_ref']['sha256'] and closed.get('status') == result.get('status'), 'Unit CLOSED/result mismatch')
                        check(result.get('identity') == expected_identity, 'Unit identity differs')
                        status = result.get('status')
                        check(status in STATES and status not in ('RUNNING', 'NOT_RUN'), 'Unexpected CLOSED native status')
                        # Original caller can close a pre-episode exception as UNKNOWN
                        # without root/condition; directory+endpoint identity only then.
                        if status != 'UNKNOWN' or 'root' in result or 'condition' in result:
                            check(result.get('root') == cluster and result.get('condition') == condition, 'Unit root/condition differs')
                        check(result.get('qualification') in (None, False), 'Qualification cannot be formal episode')
                        if 'inference_seed' in result:
                            check(type(result['inference_seed']) is int and result['inference_seed'] == summary['registered_inference_seed'], 'Observed inference seed differs')
                            summary['observed_inference_seed'] = result['inference_seed']
                        for field in ('controls_completed', 'physics_completed'):
                            value = result.get(field)
                            check(value is None or type(value) is int and value >= 0, 'Invalid native completed counter')
                            summary[field] = value
                        fingerprint = result.get('initial_fingerprint')
                        check(fingerprint is None or isinstance(fingerprint, str) and re.fullmatch('[a-f0-9]{64}', fingerprint), 'Invalid initial fingerprint')
                        summary['initial_fingerprint'] = fingerprint
                        opened_path = directory/'OPENED.json'
                        if opened_path.is_file():
                            opened, summary['opened_ref'] = reader.read(unit+'/OPENED.json')
                            check(opened.get('identity') == expected_identity, 'Unit OPENED identity differs')
                            start, end = opened.get('epoch'), closed.get('epoch')
                            for timestamp in (start, end):
                                check(timestamp is None or type(timestamp) in (int, float) and math.isfinite(timestamp), 'Nonfinite/invalid recorded epoch')
                            if start is not None and end is not None:
                                check(end >= start, 'Negative recorded wall duration')
                                summary['recorded_wall_duration_seconds'] = end-start
                        if status in ('VALID_SUCCESS', 'VALID_FAILURE', 'INVALID'):
                            check(result.get('pending_native_transaction') is None, 'Unclosed native transaction')
                        if status in ('VALID_SUCCESS', 'VALID_FAILURE'):
                            check(type(result.get('success')) is bool and result['success'] == (status == 'VALID_SUCCESS'), 'Success/status mismatch')
                        if status == 'INVALID':
                            check(result.get('success') is False, 'Invalid episode cannot succeed')
                        summary.update(status=status, evidence_state='LOCAL_CLOSED_HASH_VERIFIED', success=result.get('success') if status in ('VALID_SUCCESS', 'VALID_FAILURE') else None)
                        trace = directory/'EVENTS.jsonl'
                        if trace.is_file():
                            _, summary['trace_ref'] = reader.read(unit+'/EVENTS.jsonl', as_json=False)
                        else:
                            summary['trace_missing'] = True
                        samples = result.get('inference_ms', [])
                        check(isinstance(samples, list) and all(type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in samples), 'Invalid measured latency')
                        summary['inference_query_count'] = len(samples)
                        summary['inference_ms_mean'] = sum(samples)/len(samples) if samples else None
                        summary['termination_reason'] = result.get('reason')
                        original_rows.append(dict(result, endpoint=endpoint, root=cluster, condition=condition))
                    elif unit in observations:
                        status, ref = observe(reader, observations[unit], unit, expected_identity, now)
                        summary.update(status=status, evidence_state='CONTROLLER_OBSERVATION', observation_ref=ref)
                        original_rows.append(dict(endpoint=endpoint, root=cluster, condition=condition, status=status))
                    # A directory, OPENED marker, or unclosed RESULT alone does not
                    # establish current liveness or nonexecution. Keep native status null.
                rows.append(summary)
    counts = {s: sum(r['status'] == s for r in rows) for s in STATES}
    counts['EVIDENCE_INCOMPLETE'] = sum(r['status'] is None for r in rows)
    training = training_evidence(reader, request.get('training'), identity)
    if training.get('complete250_receipt_verified'):
        for row in rows:
            if row['endpoint'] == ENDPOINTS[1]:
                row['endpoint_weight_sha256'] = training['checkpoint_ref']['sha256']
                row['weight_identity_basis'] = 'SUPPLIED_FIXED250_FULL_CHECKPOINT_BYTES_VERIFIED_NOT_LOAD_PROOF'
    analysis = dict(status='NOT_REQUESTED', scope='Original analyzer only; no replacement estimator')
    if scientific:
        if counts['EVIDENCE_INCOMPLETE']:
            analysis = dict(status='WITHHELD_INCOMPLETE_LOCAL_EVIDENCE')
        elif not any(r['status'] != 'NOT_RUN' for r in rows):
            analysis = dict(status='NOT_RUN_NO_OBSERVED_EPISODES')
        else:
            analysis = original_analysis(request['analysis_path'], original_rows)
    result = dict(schema='pi0.modelscope.local_report.v1', observed_epoch=now, formal_run=str(root),
                  scientific_contract=contract_ref, identity=identity, roots=ROOTS, episodes=rows,
                  counts=counts, task_valid_n=counts['VALID_SUCCESS']+counts['VALID_FAILURE'],
                  observed_successes=counts['VALID_SUCCESS'], observed_task_failures=counts['VALID_FAILURE'],
                  training=training, original_scientific_analysis=analysis,
                  engineering='LOCAL_EVIDENCE_COLLECTION_ONLY_NOT_AMD_QUALIFICATION',
                  paper_eligibility='NOT_ESTABLISHED_BY_COLLECTOR',
                  provider_persistence='NOT_VERIFIED_BY_COLLECTOR', provider_release='NOT_VERIFIED_BY_COLLECTOR',
                  hardware=dict(label=request.get('hardware_label', 'UNKNOWN'), latency_scope='Observed queries on named hardware only; no cross-hardware speedup or scientific gain claim'))
    return result


def training_evidence(reader, spec, identity):
    if spec is None:
        return dict(status='NOT_SUPPLIED', complete250_receipt_verified=False)
    check(set(spec) == {'result', 'checkpoint_receipt', 'checkpoint'}, 'Explicit training evidence triple required')
    result, result_ref = reader.read(spec['result']['path'], expected_sha=spec['result']['sha256'])
    check(result.get('identity') == identity and result.get('execution_kind') == 'REAL_PI0_COMMON96', 'Training identity/execution kind mismatch')
    check(isinstance(result.get('status'), str) and type(result.get('step')) is int and 0 <= result['step'] <= 250, 'Training status/step missing')
    if spec['checkpoint_receipt'] is None or spec['checkpoint'] is None:
        check(spec['checkpoint_receipt'] is None and spec['checkpoint'] is None, 'Both checkpoint evidence references required together')
        return dict(status=result['status'], completed_step=result['step'], complete250_receipt_verified=False,
                    result_ref=result_ref, phase=result.get('phase'), error_type=result.get('error_type'),
                    receipt_tier='CHECKPOINT_NOT_SUPPLIED',
                    limitations='Original training result/failure only; no checkpoint, persistence or completion acceptance')
    receipt, receipt_ref = reader.read(spec['checkpoint_receipt']['path'], expected_sha=spec['checkpoint_receipt']['sha256'])
    _, checkpoint_ref = reader.read(spec['checkpoint']['path'], as_json=False, expected_sha=spec['checkpoint']['sha256'])
    check(result.get('identity') == receipt.get('identity') == identity, 'Training identity mismatch')
    check(result.get('execution_kind') == receipt.get('execution_kind') == 'REAL_PI0_COMMON96', 'Synthetic training not formal evidence')
    check(receipt.get('status') == 'COMMITTED' and receipt.get('object') == Path(checkpoint_ref['path']).name, 'Checkpoint receipt mismatch')
    check(Path(receipt_ref['path']).parent == Path(checkpoint_ref['path']).parent, 'Checkpoint receipt/object directory differs')
    # Original receipt references may contain the original VM absolute root.
    # Preserve it as provenance; explicit relocated file bytes bind current reads.
    check(Path(str(result.get('checkpoint_receipt', '')).replace('\\', '/')).name == Path(receipt_ref['path']).name, 'Training receipt reference differs')
    check(receipt.get('sha256') == checkpoint_ref['sha256'] and receipt.get('bytes') == checkpoint_ref['bytes'], 'Checkpoint full bytes mismatch')
    provider = receipt.get('provider', {})
    check(provider.get('tier') == 'PROVIDER_API_FULL_BYTE_SHA256_READBACK' and provider.get('sha256') == checkpoint_ref['sha256'] and provider.get('bytes') == checkpoint_ref['bytes'], 'Original provider receipt mismatch')
    check(result.get('step') == receipt.get('step') and type(result.get('step')) is int and 0 <= result['step'] <= 250, 'Training step mismatch')
    complete = result.get('status') == 'TRAINING250_DURABLE' and result['step'] == 250 and result.get('lineage_optimizer_updates') == 250
    return dict(status=result.get('status'), completed_step=result['step'], complete250_receipt_verified=complete,
                result_ref=result_ref, receipt_ref=receipt_ref, checkpoint_ref=checkpoint_ref,
                receipt_tier='ORIGINAL_RECORDED_PROVIDER_READBACK_CHECKED_OFFLINE',
                limitations='No live provider readback or checkpoint deserialization; not full-state semantic validation')


def original_analysis(path, rows):
    p = safe(path)
    # Exact trusted source pinned before import. NumPy imported only by this opt-in.
    _, ref = Reader(p.parent, 1024**2).read(p.name, as_json=False, expected_sha=ANALYSIS_SHA)
    spec = importlib.util.spec_from_file_location('pi0_frozen_scientific_analysis', p)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except ModuleNotFoundError as error:
        if error.name == 'numpy':
            return dict(status='UNAVAILABLE_NUMPY_NOT_INSTALLED', source=ref)
        raise
    return dict(status='ORIGINAL_ANALYZER_EXECUTED', source=ref, result=module.summarize(rows, ROOTS))


def render(result):
    fields = ['episode_id', 'endpoint', 'root', 'condition', 'status', 'evidence_state', 'success',
              'registered_inference_seed', 'observed_inference_seed', 'endpoint_weight_sha256', 'weight_identity_basis',
              'termination_reason', 'controls_completed', 'physics_completed', 'initial_fingerprint',
              'recorded_wall_duration_seconds', 'inference_query_count', 'inference_ms_mean',
              'result_path', 'result_sha256', 'opened_path', 'opened_sha256', 'closed_path', 'closed_sha256', 'trace_path', 'trace_sha256']
    out = io.StringIO(newline='')
    writer = csv.DictWriter(out, fields); writer.writeheader()
    for row in result['episodes']:
        flat = {k: row.get(k) for k in fields}
        for short, source in (('result', 'result_ref'), ('opened', 'opened_ref'), ('closed', 'closed_ref'), ('trace', 'trace_ref')):
            ref = row.get(source) or {}
            flat[short+'_path'], flat[short+'_sha256'] = ref.get('path'), ref.get('sha256')
        writer.writerow(flat)
    c = result['counts']
    markdown = ('# Pi0 formal-run evidence report\n\n'
                f"Registered units: 24 (two endpoints × six original roots × two conditions).\n\n"
                f"Observed successes: {c['VALID_SUCCESS']}; valid task failures: {c['VALID_FAILURE']}; "
                f"NOT_RUN: {c['NOT_RUN']}; INVALID: {c['INVALID']}; UNKNOWN: {c['UNKNOWN']}; "
                f"RUNNING: {c['RUNNING']}; incomplete evidence: {c['EVIDENCE_INCOMPLETE']}.\n\n"
                'Counts are evidence inventory. No task success rate is invented for absent or unexecuted results. '
                'UNKNOWN and incomplete evidence do not authorize replay. episodes.csv and REPORT.json preserve '
                'the full 24-unit identity mapping and raw result/trace hash references.\n\n'
                f"Training: {result['training']['status']}; fixed250 receipt verified: {result['training']['complete250_receipt_verified']}.\n\n"
                f"Scientific analysis: {result['original_scientific_analysis']['status']}. "
                'Only the original frozen analyzer computes paired effects and incomplete-design bounds.\n\n'
                'Latency is measured per observed inference query on the stated hardware. Different hardware '
                'latency does not establish improved task completion. This collector validates local evidence; '
                'it does not prove AMD engineering qualification, scientific paper eligibility, independent '
                'confirmation, provider durability, or resource release.\n')
    payloads = {'REPORT.json': json.dumps(result, indent=2, allow_nan=False).encode(),
                'episodes.csv': out.getvalue().encode(), 'REPORT.md': markdown.encode()}
    check(sum(map(len, payloads.values())) <= OUTPUT_CAP, 'Report exceeds 200 KiB cap')
    return payloads


def write_report(directory, result):
    payloads = render(result)
    directory = safe(directory)
    check(directory.parent.is_dir() and not directory.exists(), 'New output directory with existing parent required')
    check(shutil.disk_usage(directory.parent).free >= FLOOR + sum(map(len, payloads.values())), '3 GiB disk floor')
    directory.mkdir()
    for name, payload in payloads.items():
        with (directory/name).open('xb') as f:
            f.write(payload); f.flush(); os.fsync(f.fileno())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--request', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--scientific', action='store_true')
    args = p.parse_args()
    request, _ = read_external(args.request)
    result = collect(request, scientific=args.scientific)
    write_report(args.output, result)
    print(json.dumps(dict(status='LOCAL_REPORT_WRITTEN', counts=result['counts'], output=args.output)))


if __name__ == '__main__':
    main()
