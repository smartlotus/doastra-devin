"""Read-only verification of the exact dispatched screen source and identity."""
import hashlib
import json
from datetime import datetime,timezone
from pathlib import Path
from .provider_readback import code_identity
from .submit_screen import NOTEBOOK_SHA,SLUG

def main():
    from research.kaggle_adapter_20261024.account import authenticated_api
    api=authenticated_api()
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
    request=ApiGetKernelRequest();request.user_name='lotus30';request.kernel_slug=SLUG.split('/')[1]
    with api.build_kaggle_client() as client:data=client.kernels.kernels_api_client.get_kernel(request).to_dict()
    meta=data['metadata']
    if (meta['id'],meta['currentVersionNumber'])!=(140704441,1):raise ValueError('Unexpected provider identity')
    raw=Path(__file__).with_name('screen001.ipynb').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=NOTEBOOK_SHA:raise ValueError('Local notebook changed')
    expected=code_identity(json.loads(raw));actual=code_identity(json.loads(data['blob']['source']))
    if actual!=expected:raise ValueError('Provider source differs')
    receipt={'kernel_id':140704441,'version':1,'ref':SLUG,'notebook_sha256':NOTEBOOK_SHA,
        'code_ast_sha256':hashlib.sha256(json.dumps(actual).encode()).hexdigest(),'source_verified':True,
        'observed_utc':datetime.now(timezone.utc).isoformat(),'scientific_completion_asserted':False}
    path=Path('reports/kaggle_adapter_20261024/B1_EXPOSURE_SCREEN_SOURCE_READBACK_001.json')
    with path.open('x',encoding='utf-8') as stream:json.dump(receipt,stream,indent=2)
    print(json.dumps(receipt))

if __name__=='__main__':main()
