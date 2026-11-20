"""Formal admission revision: every frozen identity check, with the durable provider substituted.

The pinned line lives in research/pi0_modelscope_formal_20261028/admission.py, but that file is
bound by the qualification run's `sources` inventory, so editing it in place would invalidate the
AMD qualification it just earned.  This module therefore reuses the pinned helpers and repeats each
identity check with the same constants, and changes exactly three clauses:

* the required package assets name the ModelScope NAS provider instead of the Drive-era
  PUBLIC_STORAGE.json / drive_transport.py pair;
* the provider observation is the actual mount probe (a real round-trip), still never fabricated;
* a cloud-execution grant must exist as its own record, because the contract bytes stay
  cloud_execution_authorized=false and its SHA is pinned - lifting that gate is the owner's act,
  recorded here verbatim, not an edit to a frozen file.
"""
from pathlib import Path
import sys

from research.pi0_modelscope_formal_20261028 import admission as frozen
from research.pi0_modelscope_formal_20261028.admission import Boundary, local, read, sha

PROVIDER_ASSETS = {'MODELSCOPE_STORAGE.json', 'NAMESPACE.json', 'durable_store.py'}
SCIENCE_ASSETS = {'BACKEND_BINDING.json', 'OBSERVATION_CONTRACT.json', 'TOKENIZER_FILES.json',
                  'base/config.json', 'ASSET_REVISIONS.json'}


def execution_grant(b, contract_sha):
    """The owner's launch authorization, read from a record - never from an edited contract."""
    record = b['execution_grant']
    if not record['path'] or sha(record['path']) != record['sha256']:
        raise ValueError('Actual execution grant bytes missing')
    granted = read(record['path'])
    if granted.get('cloud_execution_authorized') is not True:
        raise PermissionError('NOT_CLOUD_EXECUTABLE: no owner grant for this contract revision')
    if granted.get('contract_sha256') != contract_sha:
        raise ValueError('Grant authorizes a different contract')
    if granted.get('durable_provider') != 'modelscope_nas':
        raise ValueError('Grant names a different durable provider')
    if granted.get('hub_upload_of_weights_or_code') is not False:
        raise ValueError('Grant must keep the owner fence against publishing weights or code')
    if not isinstance(granted.get('scope'), str) or not granted['scope'].strip():
        raise ValueError('Grant must name the scope it authorizes')
    return granted


def provider_observation(root, b):
    """The same clause as the pinned admission, pointed at the NAS probe record."""
    receipt = b['provider_observation']
    if not receipt['path'] or sha(receipt['path']) != receipt['sha256']:
        raise ValueError('Actual provider observation bytes missing')
    if receipt['session_id'] != b['session_id'] or receipt['provider'] != 'modelscope_nas':
        raise ValueError('Provider observation session or provider differs')
    observed = read(receipt['path'])
    if observed['status'] != 'NAS_MOUNT_PROBED' or observed['endpoint_verified'] is not True:
        raise ValueError('Provider observation is not a verified mount round-trip')
    storage = read(root / 'MODELSCOPE_STORAGE.json')
    if storage['provider'] != 'modelscope_nas' or storage['object_root'] != observed['object_root']:
        raise ValueError('Provider declaration and observation describe different stores')
    return observed


class SessionBoundary(Boundary):
    """The run may never outlive the instance session it was admitted into."""

    def deadline(self):
        expiry = read(self.root / 'MODELSCOPE_STORAGE.json')['session_expires_at_epoch']
        return min(self.binding['deadline_epoch'], expiry) - self.binding['closeout_reserve_seconds']


def validate(root, b, contract):
    root = Path(root).resolve()
    project = Path(b['project']).resolve()
    if b['schema'] != 'pi0.modelscope.formal.binding.v2' or b['provider'] != 'modelscope' or not b['session_id']:
        raise ValueError('Explicit actual ModelScope session binding (v2) required')
    if b['scientific_contract_sha256'] != frozen.CONTRACT_SHA or sha(contract) != frozen.CONTRACT_SHA:
        raise ValueError('Original science004 contract bytes required')
    if b['data_manifest_sha256'] != frozen.MANIFEST or b['stats_sha256'] != frozen.STATS:
        raise ValueError('Original common data/statistics required')
    if sha(root / 'ENVIRONMENT_SOURCE_LOCK.json') != frozen.LOCK_SHA or \
            sha(project / 'plans/pi0_min_train_20261021/ENVIRONMENT_SOURCE_LOCK.json') != frozen.LOCK_SHA:
        raise ValueError('Original upstream lock required')
    required = PROVIDER_ASSETS | SCIENCE_ASSETS
    if not required <= b['source_and_asset_sha256'].keys():
        raise ValueError('Required ModelScope provider/asset bindings missing')
    for name, digest in b['source_and_asset_sha256'].items():
        if sha(local(root, name)) != digest:
            raise ValueError('Bound package changed: ' + name)
    c = read(contract)
    if sha(root / 'BACKEND_BINDING.json') != c['native_backend']['source_binding']['sha256'] or \
            sha(root / 'OBSERVATION_CONTRACT.json') != c['native_backend']['fixed_reference']['sha256']:
        raise ValueError('Exact original native contracts required')
    grant = execution_grant(b, sha(contract))
    provider_observation(root, b)
    qb = frozen.check_qualification(b['qualification_run'], project)
    if (qb['base_sha256'], qb['data_manifest_sha256'], qb['stats_sha256']) != \
            (c['model']['base_sha256'], frozen.MANIFEST, frozen.STATS):
        raise ValueError('Qualified scientific identities differ')
    for name in ('base/config.json', 'TOKENIZER_FILES.json', 'ASSET_REVISIONS.json', 'ENVIRONMENT_SOURCE_LOCK.json'):
        if sha(root / name) != sha(Path(qb['assets']) / name):
            raise ValueError('Formal assets differ from qualification')
    ref = b['amd_native_binding']
    if sha(ref['path']) != ref['sha256']:
        raise ValueError('AMD native binding bytes differ')
    amd = read(ref['path'])
    if amd['schema'] != 'pi0.amd.native.python.binding.v1' or \
            Path(amd['preflight']).resolve() != Path(qb['environment']).resolve():
        raise ValueError('Native migration must bind the same qualified HIP preflight')
    native_dir = project / 'research/pi0_modelscope_native_20261028'
    if set(b['native_adapter_sources']) != {p.name for p in native_dir.glob('*.py')} or not b['native_adapter_sources']:
        raise ValueError('Complete native adapter sources required')
    for name, digest in b['native_adapter_sources'].items():
        if sha(local(native_dir, name)) != digest:
            raise ValueError('Native adapter source changed')
    revision = Path(__file__).parent
    for name, digest in b['adapter_sources'].items():
        if sha(local(revision, name)) != digest:
            raise ValueError('Formal revision source changed: ' + name)
    if set(b['adapter_sources']) != {p.name for p in revision.glob('*.py')}:
        raise ValueError('Full formal revision source inventory required')
    frozen_admission = project / 'research/pi0_modelscope_formal_20261028/admission.py'
    if sha(frozen_admission) != b['frozen_revision_sha256']['admission.py']:
        raise ValueError('The pinned admission this revision is measured against changed')
    boundary = SessionBoundary(root, b)
    boundary.before_phase()
    if sys.platform != 'linux':
        raise RuntimeError('Linux before actual HIP environment admission')
    from research.pi0_modelscope_native_20261028.gate import precompute
    native = precompute(root, read(root / 'OBSERVATION_CONTRACT.json'), amd)
    if native['status'] != 'AMD_NATIVE_ENVIRONMENT_BOUND_NOT_REPLAYED':
        raise ValueError('Versioned AMD native environment not admitted')
    return boundary, qb, grant
