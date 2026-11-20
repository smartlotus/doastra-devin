"""Root-only adapter. No authentication or provider operations except publish.

Supply original SDK snapshot and lifecycle; no new scheduler or grant issuer.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import binding

ROOT=Path(__file__).resolve().parents[3]

def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['freeze-intent','assemble','publish'])
    p.add_argument('--intent',required=True);p.add_argument('--lifecycle');p.add_argument('--snapshot')
    p.add_argument('--notebook');p.add_argument('--receipts');p.add_argument('--envelope');p.add_argument('--transport')
    p.add_argument('--store-private')
    a=p.parse_args();intent=binding.validate_intent(binding.read(a.intent))
    if a.command=='freeze-intent':
        target=Path(a.lifecycle)/'BINDING_INTENT.json'
        with target.open('x',encoding='utf8') as f:json.dump(intent,f,sort_keys=True,separators=(',',':'),allow_nan=False)
    elif a.command=='assemble':
        sys.path.insert(0,str(ROOT))
        value=binding.host_envelope(intent,lifecycle=a.lifecycle,snapshot=binding.read(a.snapshot),
            notebook=a.notebook,receipts=binding.read(a.receipts))
        binding.write(a.envelope,value)
    else:
        if binding.sha(a.transport)!=binding.TRANSPORT_SHA:raise ValueError('ORIGINAL_TRANSPORT')
        spec=importlib.util.spec_from_file_location('hold009_original_transport',a.transport)
        tr=importlib.util.module_from_spec(spec);spec.loader.exec_module(tr)
        # Root's existing private Store journals and LocalAuth; never export.
        result=binding.publish(tr.Store(tr.DriveAPI(tr.LocalAuth()),private=a.store_private),intent,a.envelope)
        print(json.dumps({'status':'ORIGINAL_STORE_PUBLIC_BINDING_COMMITTED','file_id':result['file_id'],'sha256':result['sha256']}))

if __name__=='__main__':
    try:main()
    except Exception as exc:raise SystemExit('HOLD009_HOST_'+type(exc).__name__) from None
