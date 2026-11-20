"""Explicit prospective native027 frontier routing, no implicit fallback."""
from pathlib import Path
import json
from frontier_legacy025 import checked,install,members,digest
from frontier_native026 import load as native_load
def load(base,manifest_ref,acceptance_ref,contract,eligible,packet,source):
    manifest=json.loads(checked(base,manifest_ref))
    if manifest['acceptance']!=acceptance_ref:raise ValueError('Exact Root native acceptance reference required')
    return native_load(base,manifest_ref,contract,eligible,packet,source)
