"""Prospective Windows host bridge. No CPU004 reentry and no auth on import.

Reuses the existing publisher's native lock/save functions on a fresh, pinned
original transport module. Store and Drive methods are otherwise untouched.
"""
import importlib
import importlib.util
import inspect
import os
from pathlib import Path
import sys
import uuid

from research.act_time_20261021.formal_contract import file_sha

ROOT = Path(__file__).resolve().parents[3]
STORAGE = ROOT/'scripts/colab_maintenance_20261021/storage'
TRANSPORT = ROOT/'.runtime/kaggle_adapter_20261024/act_time_packet_bound024/drive_transport.py'
PINS = {
    TRANSPORT: '442887732886fdaa2477aee965194407ab91d961fcb87fa8c7f4e73a9e360bb1',
    STORAGE/'publish_assets.py': '4ebaa910e5344b482671cabbd16f7cb8947e4bbcce864c2039573449df08dee1',
    STORAGE/'publish_assets_windows_v2.py': '238249bce11aff4507cf0626717e72018546aae05aa153bc070155310e7e04e0',
    STORAGE/'windows_access_export.py': '6f97933fa209d0798a817c4810c8fe16a0717c23f7b3c801aea8164df99edfe8',
}


def load(path, name):
    if file_sha(path) != PINS[path]: raise ValueError('Original source identity differs')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def windows_transport():
    if os.name != 'nt': raise RuntimeError('Native Windows host only')
    # The publisher has a legacy sibling import. Resolve that exact source for
    # this import only; do not invoke publisher main or its cached-master auth.
    dependency = load(STORAGE/'publish_assets.py', '_acttime005_publish_dependency')
    previous = sys.modules.get('publish_assets')
    sys.modules['publish_assets'] = dependency
    try:
        adapter = load(STORAGE/'publish_assets_windows_v2.py', '_acttime005_native_adapter')
    finally:
        if previous is None: sys.modules.pop('publish_assets', None)
        else: sys.modules['publish_assets'] = previous
    transport = load(TRANSPORT, '_acttime005_drive_'+uuid.uuid4().hex)
    transport.lock = adapter.native_lock
    transport.save = adapter.native_save
    return transport


def dependency_check():
    """Import/ABI check only: never instantiate auth, export, or call provider."""
    if os.name != 'nt': raise RuntimeError('Native Windows interpreter required')
    import numpy
    import requests
    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import Request
    sdk = ROOT/'.runtime/kaggle_adapter_20261024/venv/Lib/site-packages'
    # Append, never prepend: native scientific/Google dependencies keep priority.
    if str(sdk) not in sys.path: sys.path.append(str(sdk))
    importlib.import_module('kagglesdk.kernels.types.kernels_api_service')
    importlib.import_module('research.b1_remaining_kaggle_20261025.provider_lifecycle')
    exporter = load(STORAGE/'windows_access_export.py', '_acttime005_export_abi')
    inspect.signature(exporter.export).bind(Path('unused-access.json'), Path('unused-audit.json'),
                                          minimum=600, cached_only=False)
    return dict(status='IMPORT_AND_EXPORTER_ABI_ONLY_PASS', provider_calls=0,
                credential_reads=0, exports=0, executable=sys.executable,
                sdk_site_packages=str(sdk), numpy_version=numpy.__version__)
