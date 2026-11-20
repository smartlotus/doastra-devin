"""Adapt existing bounded range restoration to MX's original access exchange."""
from pathlib import Path
from types import SimpleNamespace
from research.b1_range_restore_20261024 import restore

class InputBoundary:
    def __init__(self,access,base):
        self.access=access;self.base=Path(base);self.inflight=False;self.sequence=0
    def ensure(self):
        if self.inflight:raise ValueError('MX renewal during an open input GET refused')
        if (self.base/'STOP').exists():raise RuntimeError('MX STOP before input range')
        self.sequence+=1
        self.access.boundary('save','INPUT_RANGE_'+str(self.sequence))
        if (self.base/'STOP').exists():raise RuntimeError('MX STOP after input exchange')

def get(reference,target,api,module,access,base,bounded):
    if access is None:raise ValueError('Original MX access exchange required')
    return restore(reference,target,SimpleNamespace(api=api,module=module),
                   InputBoundary(access,base),bounded)
