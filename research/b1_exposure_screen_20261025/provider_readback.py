"""Read-only identity verification for the single frozen qualification submission."""
import ast
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

REF='lotus30/doastra-b1-exposure-backend-qualification-001'
NOTEBOOK_SHA='a66cdc0d16bdbbe26be2103a62931c7e5b93b6a0d72f7848a301fa8c93b29969'

def code_identity(notebook):
    result=[]
    for cell in notebook['cells']:
        if cell['cell_type']!='code':continue
        source=cell['source']
        if isinstance(source,list):source=''.join(source)
        result.append(ast.dump(ast.parse(source),include_attributes=False))
    return result

def main():
    from research.kaggle_adapter_20261024.account import authenticated_api
    api=authenticated_api()
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
    request=ApiGetKernelRequest();request.user_name='lotus30';request.kernel_slug=REF.split('/')[1]
    with api.build_kaggle_client() as client:
        data=client.kernels.kernels_api_client.get_kernel(request).to_dict()
    meta=data['metadata']
    if meta['id']!=140703214 or meta['currentVersionNumber']!=1:
        raise ValueError('Unexpected provider kernel/version')
    raw=Path(__file__).with_name('qualification001.ipynb').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=NOTEBOOK_SHA:raise ValueError('Local notebook changed')
    expected=code_identity(json.loads(raw));actual=code_identity(json.loads(data['blob']['source']))
    if actual!=expected:raise ValueError('Provider executable source differs')
    status=api.kernels_status(REF).to_dict()['status']
    receipt={'kernel_id':meta['id'],'version':1,'ref':REF,'status':status,
        'observed_utc':datetime.now(timezone.utc).isoformat(),'notebook_sha256':NOTEBOOK_SHA,
        'code_ast_sha256':hashlib.sha256(json.dumps(actual).encode()).hexdigest(),
        'source_verified':True,'code_cells':len(actual)}
    destination=Path('reports/kaggle_adapter_20261024/B1_EXPOSURE_QUAL_PROVIDER_READBACK_001.json')
    with destination.open('x',encoding='utf-8') as stream:json.dump(receipt,stream,indent=2)
    print(json.dumps(receipt))

if __name__=='__main__':main()
