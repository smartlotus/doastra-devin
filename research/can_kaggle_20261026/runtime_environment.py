"""Reuse shared exact-interpreter environment isolation for Can invocation.

Pure environment construction plus an injectable subprocess adapter. Does not
prepare/install an interpreter, read credentials, grant admission or launch by
itself. Root must provide a prepared exact bootstrap venv and its receipt.
"""
import subprocess
from pathlib import Path
from runtime_adapter import ROOT, module

SHARED = ROOT / 'research/act_eval_suffix_kaggle_20261026/exact_runtime_integration.py'


def clean_can_environment(runtime, source_root, inherited):
    # Only the shared pure environment function is used, never ACT preparation,
    # source checks, models, science entries or environment installation.
    return module(SHARED).clean_environment(runtime, source_root, inherited)


def isolated_runner(runtime, source_root, run=subprocess.run):
    """Pass as run_admitted(..., runner=...) after root's real admission.

The runner receives the original Can argv and remains a single call. Existing
CAN_ACCESS_TOKEN_FILE and contract SHA are preserved as opaque environment
values; nothing reads their contents or serializes the environment.
"""
    def call(argv, **kwargs):
        kwargs['env'] = clean_can_environment(runtime, source_root, kwargs['env'])
        return run(argv, **kwargs)
    return call
