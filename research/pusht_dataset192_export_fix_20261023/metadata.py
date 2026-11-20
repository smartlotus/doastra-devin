"""Read the two real, closed scientific metadata files before VM release."""
from pathlib import Path
import hashlib
import json


def collect(client, base, run, final):
    if final.get('status') not in ('DATA192_PORTABLE_PROVIDER_COMMITTED','DATA192_SHARDS_SAVED_PENDING_INDEPENDENT_READBACK'):
        raise ValueError('Successful closed portable output required')
    compute=final['compute_result'];receipt=compute['receipt']
    output=Path(run)/'SCIENTIFIC_METADATA';output.mkdir(exist_ok=False)
    refs={}
    for name in ('manifest.json','ADMISSION_RECEIPT.json'):
        target=output/name
        client.download(base+'/portable_independent_root/'+name,str(target))
        if not 0<target.stat().st_size<=4*1024*1024:raise ValueError('Small scientific metadata bound exceeded')
        refs[name]=dict(path=str(target),bytes=target.stat().st_size,sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    manifest=json.loads((output/'manifest.json').read_bytes())
    actual_receipt=json.loads((output/'ADMISSION_RECEIPT.json').read_bytes())
    if (refs['manifest.json']['sha256']!=compute['manifest_sha256'] or
            refs['manifest.json']['sha256']!=receipt['manifest_sha256'] or actual_receipt!=receipt):
        raise ValueError('Closed scientific metadata differs from compute receipt')
    canonical=json.dumps({k:v for k,v in manifest.items() if k!='contract_id'},sort_keys=True,
                         ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf8')
    if manifest.get('contract_id')!=hashlib.sha256(canonical).hexdigest():
        raise ValueError('Portable manifest contract digest differs')
    if manifest.get('schema')!='doastra.round2.portable.v1' or len(manifest.get('episodes',[]))!=96:
        raise ValueError('Actual portable96 manifest required')
    return dict(status='EXACT_CLOSED_SCIENTIFIC_METADATA_READBACK',files=refs,
                provider_full_readback_pending=True,release_pending=True)
