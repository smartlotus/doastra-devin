"""Construct the exact Objective017 request; no network or dispatch side effects."""
import hashlib
import json
from pathlib import Path

from .overlay import REF, BASE, REPORT, verify_files
from .notebook import CODE, BOOTSTRAP, ENV_SHA
from research.b1_exposure_screen_20261025.provider_readback import code_identity

# Frozen identity of the pair001 transaction: the host journal binds this exact
# string, so editing it would make attempt 001 unverifiable. Kaggle derives a
# kernel's slug from its title, which is why this value never matched the real
# response; attempt 002 needs its own revision module carrying the derived slug
# below, not a change to this constant.
KERNEL = 'lotus30/doastra-b1-objective017-pair001'
ACTUAL_DERIVED_SLUG = 'lotus30/doastra-b1-objective017-uniform-vs-dx4-pair001'
INPUTS = ['lotus30/doastra-b1-exposure-qual-20261025/1',
          'lotus30/doastra-original-cp313-environment-20261024-v2/1', REF+'/1']


def prepare(notebook, readback):
    """Requires actual full source-overlay readback, not a publication intent."""
    files = verify_files(BASE/'packet001')
    receipt = json.loads(Path(readback).read_bytes())
    if receipt != {'status': 'PRIVATE_VERSION1_FULL_BYTES_VERIFIED', 'ref': REF+'/1',
                   'files': files, 'gpu_calls': 0}:
        raise ValueError('Full exact private overlay readback required')
    raw = Path(notebook).read_bytes()
    binding_raw = (BASE/'packet001/PAIR_BINDING.json').read_bytes()
    binding = json.loads(binding_raw)
    expected_code = ('BINDING_SHA=' + repr(hashlib.sha256(binding_raw).hexdigest()) + '\n'
                     'CANDIDATE_ID=' + repr(binding['candidate_id']) + '\n'
                     'ENV_SHA=' + repr(ENV_SHA) + '\n'
                     'BOOTSTRAP=' + repr(BOOTSTRAP) + '\n' + CODE)
    expected_notebook = {'cells': [{'cell_type': 'code', 'source': expected_code}]}
    if code_identity(json.loads(raw)) != code_identity(expected_notebook):
        raise ValueError('Notebook is not the reviewed current implementation')
    return {'slug': KERNEL, 'new_title': 'Doastra B1 Objective017 Uniform vs dx4 Pair001',
            'text': raw.decode('utf-8'), 'language': 'python', 'kernel_type': 'notebook',
            'is_private': True, 'enable_gpu': True, 'enable_tpu': False,
            'enable_internet': False, 'dataset_data_sources': INPUTS,
            'session_timeout_seconds': 2400, 'machine_shape': 'NvidiaTeslaT4'}


def sdk_request(fields):
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest, KernelExecutionType
    request = ApiSaveKernelRequest()
    for name, value in fields.items():
        setattr(request, name, value)
    request.kernel_execution_type = KernelExecutionType.SAVE_AND_RUN_ALL
    return request
