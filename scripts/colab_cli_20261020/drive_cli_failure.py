"""Sanitized Drive handshake failure evidence; no network, auth or VM control."""
import json
from pathlib import Path
import re
import time


class DriveFailureStream:
    """Observe the official CLI's exact failure line without persisting its HTML/URLs."""
    def __init__(self,stream,receipt,scope):
        self.stream=stream
        self.receipt=Path(receipt)
        self.scope={k:scope[k] for k in ('endpoint','contract_id','session','attempt') if k in scope}
        self.tail=''

    def write(self,text):
        result=self.stream.write(text)
        self.tail=(self.tail+str(text))[-8192:]
        found=re.search(r'Error propagating:\s*(\d{3})',self.tail)
        if found and not self.receipt.exists():
            # Only fixed metadata and an integer status are retained. In
            # particular, no OAuth state, authorization URL, token or HTML.
            event=dict(schema='drive-cli-propagation-failure-v1',
                phase='DRIVE_CREDENTIAL_PROPAGATION_POST',http_status=int(found.group(1)),
                observed_wall=time.time(),**self.scope,
                disposition='Known preparation failure; not scientific failure or permission to retry')
            self.receipt.parent.mkdir(parents=True,exist_ok=True)
            try:
                with self.receipt.open('x',encoding='utf8') as f:
                    json.dump(event,f,indent=2);f.write('\n')
            except FileExistsError:pass
        return result

    def flush(self):return self.stream.flush()
    def __getattr__(self,name):return getattr(self.stream,name)


def matching_failure(path,allocation):
    """Read-only gate for a future controller; rejects stale/foreign receipts."""
    path=Path(path)
    if not path.exists():return None
    event=json.loads(path.read_text(encoding='utf-8-sig'))
    if (event.get('schema')!='drive-cli-propagation-failure-v1' or
            event.get('endpoint')!=allocation['endpoint'] or
            event.get('contract_id')!=allocation['contract_id'] or
            event.get('observed_wall',0)<allocation['allocated_wall']):
        return None
    return event
