"""Read-only, bounded-page SDK download for the mounted reference probe.

Run in the project SDK interpreter. This never saves, cancels or restarts a job.
The caller bounds wall time; interrupted downloads remain in their attempt folder.
"""
import argparse
import json
from pathlib import Path
import re

from research.pusht_formal_act_20261024.portable_unit.manifest import atomic,read,sha
from research.b1_exposure_screen_20261025.provider_readback import code_identity
from .provider_snapshot import snapshot

TERMINAL={'COMPLETE','ERROR','CANCELLED','CANCELED','CANCEL_ACKNOWLEDGED'}
PREFIX='b1_mounted_reference001_qual/'
PATTERN=r'^b1_mounted_reference001_qual/(?:.*[.](?:json|log)|RESULTS[.]tar)$'


def normalize_ref(value):
    # Keep this SDK bridge independent of the controller's NumPy imports.
    if isinstance(value,str) and value.startswith('/code/'):value=value[6:]
    if not isinstance(value,str) or not re.fullmatch(r'lotus30/[a-z0-9][a-z0-9-]*',value):
        raise ValueError('Exact private-account notebook ref required')
    return value


def identity(value,submission,notebook):
    ref=normalize_ref(submission['ref'])
    if (type(submission['kernelId']) is not int or submission['kernelId']<=0
            or type(submission['versionNumber']) is not int or submission['versionNumber']!=1):
        raise ValueError('Exact first provider version required')
    expected=code_identity(notebook)
    for side in ('before','after'):
        current=value[side];meta=current['metadata']
        if ((meta['id'],meta['currentVersionNumber'])!=(submission['kernelId'],1)
                or normalize_ref(meta['ref'])!=ref
                or code_identity(json.loads(current['blob']['source']))!=expected):
            raise ValueError('Provider source/version/ref changed')
    status=value['status']['status']
    if status not in TERMINAL:raise ValueError('Provider not terminal; no download or replay')
    return status


def download(api,submission,notebook,destination,*,query=snapshot):
    destination=Path(destination)
    destination.mkdir(parents=True,exist_ok=False)
    ref=normalize_ref(submission['ref']);payload=destination/'files';payload.mkdir()
    atomic(destination/'INTENT.json',dict(submission=submission,automatic_replay=False,
        scope='B1_SEGMENT003_MOUNTED_REFERENCE_QUAL001',max_pages=8,download_only=True))
    try:
        before=query(ref);atomic(destination/'BEFORE.json',before)
        status=identity(before,submission,notebook)
        token='';seen_tokens=set();files={}
        for page in range(8):
            # Explicit empty token disables this SDK's unbounded automatic paging.
            names,following=api.kernels_output(ref,path=str(payload.resolve()),file_pattern=PATTERN,
                quiet=True,force=False,page_token=token,page_size=100)
            atomic(destination/('PAGE_'+str(page)+'.json'),dict(files=names,next_page_token=following))
            for name in names:
                path=Path(name).resolve();relative=path.relative_to(payload.resolve()).as_posix()
                if not relative.startswith(PREFIX) or relative in files or not path.is_file():
                    raise ValueError('Unexpected or duplicate output path')
                files[relative]=dict(bytes=path.stat().st_size,sha256=sha(path))
            if not following:break
            if following in seen_tokens:raise ValueError('Repeated output cursor')
            seen_tokens.add(following);token=following
        else:raise ValueError('Output index exceeds frozen download scope')
        after=query(ref);atomic(destination/'AFTER.json',after)
        if identity(after,submission,notebook)!=status:raise ValueError('Provider terminal state changed')
        result=dict(status='OUTPUT_BYTES_DOWNLOADED_NOT_ACCEPTED',provider_status=status,
            submission=submission,files=files,download_root=str((payload/PREFIX).resolve()),
            resource_release_verified=False,formal_campaign_admitted=False)
        atomic(destination/'DOWNLOAD.json',result)
        return result
    except BaseException as error:
        atomic(destination/'ERROR.json',dict(status='PARTIAL_RETAINED_NO_TASK_REPLAY',error_type=type(error).__name__))
        raise


def main():
    p=argparse.ArgumentParser()
    for name in ('submission','notebook','destination'):p.add_argument('--'+name,required=True)
    a=p.parse_args()
    from research.kaggle_adapter_20261024.account import authenticated_api
    try:
        result=download(authenticated_api(),read(a.submission),read(a.notebook),a.destination)
        print(json.dumps({k:result[k] for k in ('status','provider_status','download_root')}))
    except Exception as error:
        print(json.dumps(dict(error_type=type(error).__name__,status='READBACK_FAILED_NO_TASK_REPLAY')))
        raise SystemExit(1)


if __name__=='__main__':main()
