"""Independent provider source, journals and raw checkpoint acceptance."""
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import tarfile
from research.pusht_formal_act_20261024.portable_unit.manifest import read, atomic, sha
from research.b1_exposure_screen_20261025.readback import read_archive
from research.b1_exposure_screen_20261025.provider_readback import code_identity
from .submit_cross_kernel import ROOT, REPORT, NOTEBOOK_SHA

# Kaggle canonicalized the requested slug from the submitted notebook title.
SLUG='lotus30/doastra-b1-cross-kernel-qualification001'
KERNEL_ID=140714677


def provider_source():
    from research.kaggle_adapter_20261024.account import authenticated_api
    api=authenticated_api()
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
    request=ApiGetKernelRequest();request.user_name='lotus30';request.kernel_slug=SLUG.split('/')[1]
    with api.build_kaggle_client() as client:
        result=client.kernels.kernels_api_client.get_kernel(request).to_dict()
    submission=read(REPORT/'CROSS_KERNEL_SUBMISSION_001.json');meta=result['metadata']
    if ((meta['id'],meta['currentVersionNumber'])!=(KERNEL_ID,1)
            or (submission['kernelId'],submission['versionNumber'])!=(KERNEL_ID,1)
            or submission['versionNumber']!=1 or submission['ref']!='/code/'+SLUG):
        raise ValueError('Exact submitted provider identity differs')
    nb=Path(__file__).with_name('cross_kernel001.ipynb')
    if sha(nb)!=NOTEBOOK_SHA:raise ValueError('Frozen notebook differs')
    original=code_identity(json.loads(nb.read_bytes()))
    if original!=code_identity(json.loads(result['blob']['source'])):
        raise ValueError('Provider source differs')
    out=dict(kernel_id=meta['id'],version=meta['currentVersionNumber'],ref=SLUG,
        notebook_sha256=NOTEBOOK_SHA,source_verified=True,
        code_ast_sha256=hashlib.sha256(json.dumps(original).encode()).hexdigest(),
        observed_utc=datetime.now(timezone.utc).isoformat())
    atomic(REPORT/'CROSS_KERNEL_SOURCE_READBACK_001.json',out)
    print('PROVIDER_SOURCE_VERIFIED')


def audit(download, provider, terminal):
    from research.pusht_formal_act_20261024.portable_unit.state import fingerprint
    from .gpu_qualification import FIELDS
    from .cross_kernel import SCOPE, STAGE_SHA, SPLIT_SHA, ARCHIVE_SHA
    submission=read(REPORT/'CROSS_KERNEL_SUBMISSION_001.json')
    if ((provider['kernel_id'],provider['version'],provider['ref'],provider['notebook_sha256'],provider['source_verified'])
            !=(KERNEL_ID,1,SLUG,NOTEBOOK_SHA,True)
            or submission['kernelId']!=KERNEL_ID
            or terminal['kernel_id']!=KERNEL_ID or terminal['version']!=1
            or terminal['provider']['status']!='COMPLETE'):
        raise ValueError('Exact source and terminal COMPLETE required')
    arcs=list(Path(download).rglob('RESULTS.tar'));receipts=list(Path(download).rglob('ARCHIVE.json'))
    if len(arcs)!=1 or len(receipts)!=1:raise ValueError('One exact output required')
    inventory,docs=read_archive(arcs[0],read(receipts[0]))
    supervisor=docs['SUPERVISOR_INTENT.json'];end=docs['result/TERMINAL.json']
    exit=docs['CHILD_EXIT.json'];begin=docs['result/INTENT.json']
    if ((supervisor['seconds'],supervisor['shutdown_grace'],supervisor['automatic_replay'])!=(240,30,False)
            or exit['returncode']!=0 or exit['timed_out'] or exit['forced_kill']):
        raise ValueError('Original clean bounded supervisor required')
    keys=('construction_attempts','update_attempts','update_returns','formal_updates','native_calls')
    for name,expected in [('INTENT',(0,0,0,0,0)),('CONSTRUCTION_STARTED',(1,0,0,0,0)),
                          ('UPDATE_STARTED',(1,1,0,0,0)),('TERMINAL',(1,1,1,0,0))]:
        doc=docs['result/'+name+'.json']
        if doc['scope']!=SCOPE or tuple(doc[k] for k in keys)!=expected or doc['owner']!=begin['owner']:
            raise ValueError('Exact operation journal differs')
    if end['status']!='COMPLETE' or end['owner']['pid']!=docs['CHILD_STARTED.json']['pid']:
        raise ValueError('Incomplete or foreign worker')
    original=docs['result/original/STAGE1.json'];pred=docs['result/PREDECESSOR.json']
    if (inventory['result/original/STAGE1.json']!=STAGE_SHA
            or inventory['result/original/split.pt']!=SPLIT_SHA
            or pred['archive_sha256']!=ARCHIVE_SHA or pred['kernel_id']!=140710099 or pred['version']!=1
            or pred['original_owner']!=original['owner'] or pred['current_owner']!=end['owner']
            or original['owner']['boot_id']==end['owner']['boot_id']
            or docs['result/RUNTIME.json']!=original['runtime']):
        raise ValueError('Original reference or distinct instance identity differs')
    import torch
    with tarfile.open(arcs[0]) as source:
        value=torch.load(io.BytesIO(source.extractfile('result/step2.pt').read()),map_location='cpu',weights_only=False)
    actual={k:fingerprint(value[k]) for k in FIELDS}
    claim=docs['result/QUALIFICATION.json'];metrics=docs['result/UPDATE_RESULT.json']
    if (actual!=original['fingerprints'] or actual!=claim['fingerprints']
            or value['step']!=2 or value['sampled_windows']!=8
            or {k:v for k,v in metrics.items() if k!='elapsed_s'}!=original['second_metrics']):
        raise ValueError('Raw cross-kernel endpoint or update metrics differ')
    return dict(status='CROSS_KERNEL_FULL_STATE_EVIDENCE_ACCEPTED_NOT_FORMAL_ADMISSION',
        provider=provider,archive_sha256=sha(arcs[0]),raw_fingerprints=actual,
        policy_constructions=1,optimizer_calls=1,formal_updates=0,native_calls=0,
        cross_kernel_verified=True,drive_persistence_verified=False,
        formal_controller_admitted=False)


if __name__=='__main__':
    import sys
    if sys.argv[1:] == ['source']:provider_source()
    elif sys.argv[1:] == ['accept']:
        result=audit(REPORT/'cross_kernel_output001',read(REPORT/'CROSS_KERNEL_SOURCE_READBACK_001.json'),
                     read(REPORT/'CROSS_KERNEL_TERMINAL_001.json'))
        atomic(REPORT/'CROSS_KERNEL_ACCEPTANCE_001.json',result);print(result['status'])
    else:raise SystemExit('Use source or accept')
