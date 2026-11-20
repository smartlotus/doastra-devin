"""Explicit owner call only: use S mainline writer and snapshot short credentials."""
from pathlib import Path
import sys,json,time,os
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))

def snapshot(audit_path,target):
    from scripts.colab_maintenance_20261021.storage.mainline_access_v3 import export_mainline
    from scripts.colab_maintenance_20261021.runtime.capture import protect
    from research.pusht_dataset192_cloud_20261022.common import sha
    target=Path(target).resolve();target.relative_to(ROOT/'reports/pusht_dataset192_cloud_20261022')
    if target.exists():raise FileExistsError('Existing snapshot forbids a repeated refresh/publication attempt')
    target.parent.mkdir(parents=True,exist_ok=True);protect(target.parent)
    result=export_mainline(Path(audit_path),minimum=3500,force_refresh=False)
    if result.get('status')!='MAINLINE_ACCESS_V2_READY':raise RuntimeError('Existing S writer not READY; no automatic retry')
    original=Path(result['access_path']);raw=original.read_bytes();value=json.loads(raw)
    if sha(original)!=result['access_sha256'] or set(value)!={'access_token','expires_at_epoch','scopes'} or value['expires_at_epoch']<=time.time()+2700:
        raise ValueError('Actual canonical short bytes/validity mismatch')
    with target.open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    protect(target.parent,verify=True)
    return dict(path=str(target),sha256=sha(target),actual_expiry_epoch=value['expires_at_epoch'],S_receipt=result)
