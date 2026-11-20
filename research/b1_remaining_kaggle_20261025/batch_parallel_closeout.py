"""Parallel-account terminal facts, never a replacement release certificate.

Saved legacy samples may explain a failed closeout but cannot grant release.
No provider operations occur on import or during audit/receipt validation.
"""
from datetime import datetime
import hashlib
import json
import math

from .batch_mode import POLICY, TERMINAL
from .reference_outputs import normalize_ref
from research.b1_exposure_screen_20261025.provider_readback import code_identity
from research.pusht_formal_act_20261024.portable_unit.manifest import read, sha, digest


def version_snapshot(api, submission):
    """Optional future read bridge: explicitly request the submitted version.

    Response has no session ID or resource-release field. Never invent either.
    Caller owns a bounded process deadline and persistence of raw read evidence.
    """
    from .provider_snapshot import sdk_read
    from kagglesdk.kernels.types.kernels_api_service import (
        ApiGetKernelRequest, ApiGetKernelSessionStatusRequest)
    ref = normalize_ref(submission['ref'])
    owner, slug = ref.split('/')
    if type(submission['version']) is not int or submission['version'] < 1:
        raise ValueError('Positive exact version required')
    request = ApiGetKernelRequest(); request.user_name = owner; request.kernel_slug = slug
    status_request = ApiGetKernelSessionStatusRequest()
    status_request.user_name = owner; status_request.kernel_slug = slug
    status_request.version_label = api._kernel_version_label(str(submission['version']))
    before = sdk_read(api, 'get_kernel', request).to_dict()
    status = sdk_read(api, 'get_kernel_session_status', status_request).to_dict()
    after = sdk_read(api, 'get_kernel', request).to_dict()
    from datetime import timezone
    return dict(before=before, status=status, after=after,
                observed_utc=datetime.now(timezone.utc).isoformat(),
                status_request=dict(ref=ref, version_label=status_request.version_label))


def audit(samples, submission, notebook, policy_path):
    if read(policy_path) != POLICY:
        raise ValueError('Original authorized policy differs')
    if len(samples) != 2:
        raise ValueError('Exactly two observations required')
    if type(submission['version']) is not int or type(submission['kernel_id']) is not int:
        raise ValueError('Exact numeric submission identity required')
    expected = code_identity(read(notebook)); times = []; statuses = []; explicit = []
    quotas = []
    for sample in samples:
        when = datetime.fromisoformat(sample['observed_utc'])
        if when.utcoffset() is None: raise ValueError('Aware observation required')
        times.append(when)
        for side in ('before', 'after'):
            value = sample[side]; meta = value['metadata']
            if ((meta['id'], meta['currentVersionNumber']) != (submission['kernel_id'], submission['version'])
                or normalize_ref(meta['ref']) != normalize_ref(submission['ref'])
                or code_identity(json.loads(value['blob']['source'])) != expected):
                raise ValueError('Source/version/ref changed')
        status = sample['status']['status']
        if status not in TERMINAL: raise ValueError('Terminal status not confirmed')
        statuses.append(status)
        request = sample.get('status_request')
        if request is not None and request != dict(ref=normalize_ref(submission['ref']), version_label='v'+str(submission['version'])):
            raise ValueError('Status request identity differs')
        explicit.append(request is not None)
        q = sample.get('quota')
        if q is not None:
            for key in ('time_used', 'time_reserved', 'total_time_allowed'):
                if type(q[key]) not in (int, float) or not math.isfinite(q[key]) or q[key] < 0:
                    raise ValueError('Malformed quota observation')
        quotas.append(q)
    if statuses[0] != statuses[1] or (times[1]-times[0]).total_seconds() < 30:
        raise ValueError('Consistent spaced terminal observations required')
    return dict(schema='b1.parallel-terminal-facts.v1', kernel_id=submission['kernel_id'],
        version=submission['version'], ref=normalize_ref(submission['ref']),
        public_api_status=statuses[-1], exact_source_terminal_observed=True,
        explicit_version_status_request=all(explicit), observed_utc=times[-1].isoformat(),
        control_policy_sha256=digest(POLICY), notebook_sha256=sha(notebook),
        samples_sha256=digest(samples), account_quota_observations=quotas,
        quota_attribution='UNKNOWN', session_identity='UNKNOWN',
        task_resource_release='UNKNOWN', account_resource_release='UNKNOWN',
        interactive_sessions_enumerated=False, release_verified=False,
        original_closeout_gate_satisfied=False, automatic_replay=False,
        disposition='TERMINAL_FACTS_ONLY_NOT_RELEASE_OR_COMMIT_ADMISSION')


def validate_receipt(value, samples, submission, notebook, policy_path):
    expected = audit(samples, submission, notebook, policy_path)
    if value != expected: raise ValueError('Terminal fact receipt changed')
    return value


def require_release(value):
    """Deliberately unusable as legacy commit/release admission."""
    raise ValueError('Per-task resource release remains unconfirmed; terminal facts are not release')


def audit_persisted_log(receipt, body, submission):
    """Verify worker-persisted log transport evidence, without echoing its body.

    Official installed kernels_logs_stream and GetKernelSessionLogsStream
    document application/json fallback as a terminated notebook session.
    This does not enumerate other interactive sessions or free account quota.
    """
    if not isinstance(body, bytes): raise ValueError('Original response bytes required')
    expected_path = '/v1/kernels/logs/stream/' + normalize_ref(submission['ref'])
    if (receipt['request_method'] != 'GET' or receipt['request_path'] != expected_path
        or receipt['version_label'] != 'v'+str(submission['version'])
        or receipt['http_status'] != 200
        or receipt['content_type'].split(';', 1)[0].strip().lower() != 'application/json'
        or receipt['response_bytes'] != len(body)
        or receipt['response_sha256'] != hashlib.sha256(body).hexdigest()):
        raise ValueError('Exact version persisted JSON transport evidence required')
    when = datetime.fromisoformat(receipt['observed_utc'])
    if when.utcoffset() is None: raise ValueError('Aware log observation required')
    events = json.loads(body)
    if not isinstance(events, list) or not events:
        raise ValueError('Nonempty persisted log event array required')
    for event in events:
        if (not isinstance(event, dict) or not {'stream_name','time','data'} <= event.keys()
            or not isinstance(event['stream_name'], str) or not isinstance(event['data'], str)
            or type(event['time']) not in (str, int, float)
            or (type(event['time']) in (int,float) and not math.isfinite(event['time']))):
            raise ValueError('Unknown persisted event shape')
    return dict(task_session_terminated=True, basis='EXACT_VERSION_PERSISTED_LOG_FALLBACK',
                transport_receipt_sha256=digest(receipt), response_sha256=receipt['response_sha256'],
                response_bytes=len(body), event_count=len(events), observed_utc=when.isoformat(),
                account_resource_release='UNKNOWN', interactive_sessions_enumerated=False,
                release_verified=False,
                disposition='REQUIRES_SOURCE_BRACKETING_AND_FULL_OUTPUT_WORKER_EXIT_BINDING')
