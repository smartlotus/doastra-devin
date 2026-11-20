"""Select the SDK's existing pure WebSocket package without replacing global imports."""
import hashlib
import importlib.util
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[4]
PACKAGE=ROOT/'.runtime/colab_cli_20261020/venv/lib/python3.12/site-packages/websocket'
PIN={'__init__.py':'ace447d39bec2d5152bb44301e4a5204bb1a2e62efd7db69a95856ddfef76e47',
     '_app.py':'04b2c6d431480c6c10282db90f5f08ba6399af73155ece346cd8a1148045a1ff'}
ALIAS='_doastra_installed_sdk_websocket_192'


def load_websocket():
    for name,digest in PIN.items():
        if hashlib.sha256((PACKAGE/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Existing SDK WebSocket source differs: '+name)
    if ALIAS in sys.modules:module=sys.modules[ALIAS]
    else:
        spec=importlib.util.spec_from_file_location(ALIAS,PACKAGE/'__init__.py',submodule_search_locations=[str(PACKAGE)])
        module=importlib.util.module_from_spec(spec);sys.modules[ALIAS]=module
        try:spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(ALIAS,None);raise
    if Path(module.__file__).resolve()!=PACKAGE/'__init__.py' or module.__version__!='1.9.2':
        raise ValueError('Wrong SDK WebSocket module selected')
    if not all(callable(getattr(module.WebSocketApp,name,None)) for name in ('send_text','send_bytes','run_forever')):
        raise ValueError('SDK WSSession protocol methods unavailable')
    return module
