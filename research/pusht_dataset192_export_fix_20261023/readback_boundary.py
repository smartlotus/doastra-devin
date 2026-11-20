"""Host-only post-release renewal at complete verified provider part boundaries."""
from pathlib import Path
import json
import time
try:
    from .boundary import credential,REQUIRED
except ImportError:
    from boundary import credential,REQUIRED

class ReadbackBoundary:
    def __init__(self,active,private,producer,protect=lambda p:None):
        self.active=Path(active);self.private=Path(private);self.producer=producer
        self.protect=protect;self.sequence=0;self.failed=False;self.inflight=False
    def ensure(self):
        if self.inflight:raise ValueError('No renewal during a part GET')
        if self.failed:raise RuntimeError('Failed producer event must not replay')
        value=json.loads(self.active.read_bytes())
        if value['expires_at_epoch']>time.time()+REQUIRED:return
        self.sequence+=1;folder=self.private/('generation_'+str(self.sequence));folder.mkdir();self.protect(folder)
        self.failed=True
        audit=self.producer(folder/'S_AUDIT.json',minimum=3500,force_refresh=False,route_mode='DIRECT')
        if audit['status']!='MAINLINE_ACCESS_V2_READY':raise ValueError('S readback generation unavailable')
        candidate=folder/'access.json';candidate.write_bytes(Path(audit['access_path']).read_bytes())
        credential(candidate,audit['access_sha256'],REQUIRED)
        self.active=candidate;self.failed=False
