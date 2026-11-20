"""Fetch only the five owner-pinned tokenizer files using current default HF auth.

Never login, switch accounts, expose tokens, request weights or retry a known
gate without a new credential event. Raw errors remain in the new private dir.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import traceback

ROOT=Path(__file__).resolve().parents[3]
REPORT=ROOT/'reports/colab_maintenance_20261021/storage'
EXPECTED={'added_tokens.json','special_tokens_map.json','tokenizer_config.json',
          'tokenizer.json','tokenizer.model'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination',type=Path,required=True)
    parser.add_argument('--receipt',type=Path,required=True)
    args=parser.parse_args()
    destination=args.destination.resolve()
    destination.relative_to((REPORT/'.private').resolve())
    if args.receipt.exists() or not destination.is_dir() or any(destination.iterdir()):
        raise ValueError('New empty verified private directory and new receipt required')
    os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1'
    os.environ['HF_HUB_DISABLE_XET']='1'
    os.environ['HF_HUB_ETAG_TIMEOUT']='15'
    os.environ['HF_HUB_DOWNLOAD_TIMEOUT']='30'
    logging.disable(logging.CRITICAL)
    from huggingface_hub import get_token,hf_hub_download
    spec_path=ROOT/'plans/pi0_min_train_20261021/ASSET_REVISIONS.json'
    original=spec_path.read_bytes();spec=json.loads(original)
    if (spec['tokenizer_repo']!='google/paligemma-3b-pt-224' or
            spec['tokenizer_revision']!='35e4f46485b4d07967e7e9935bc3786aad50687c' or
            {x['rfilename'] for x in spec['tokenizer_files']}!=EXPECTED):
        raise ValueError('Owner fixed repo/revision/five-file identity differs')
    result=dict(schema='doastra.storage.pi0_tokenizer_fetch.v1',
        observed_at_utc=datetime.now(timezone.utc).isoformat(),
        repo=spec['tokenizer_repo'],revision=spec['tokenizer_revision'],
        owner_asset_spec_sha256=hashlib.sha256(original).hexdigest(),
        credential_context='Existing Windows default HF context after new reported CLI login event',
        files=[],new_login=0,model_weight_downloads=0,VM=0)
    try:
        if not get_token():raise RuntimeError('DEFAULT_HF_CREDENTIAL_ABSENT_NO_REMOTE_GATE_REPLAY')
        for item in spec['tokenizer_files']:
            name=item['rfilename']
            if not 0<item['size']<20*1024*1024:raise ValueError('Small tokenizer file bound differs')
            path=Path(hf_hub_download(repo_id=spec['tokenizer_repo'],
                revision=spec['tokenizer_revision'],filename=name,
                local_dir=destination,cache_dir=destination/'.cache'))
            path.resolve().relative_to(destination)
            data=path.read_bytes();size=len(data);checksum=hashlib.sha256(data).hexdigest()
            blob=hashlib.sha1(b'blob '+str(size).encode()+b'\0'+data).hexdigest()
            if size!=item['size']:raise ValueError('Fixed file length differs')
            if 'lfs' in item:
                if checksum!=item['lfs']['sha256']:raise ValueError('Fixed LFS SHA256 differs')
            elif blob!=item['blobId']:raise ValueError('Fixed Git blob identity differs')
            result['files'].append(dict(filename=name,path=path.resolve().as_posix(),bytes=size,
                sha256=checksum,git_blob_sha1=blob,status='FIXED_REVISION_CONTENT_VERIFIED'))
        result.update(status='ALL_FIVE_FIXED_TOKENIZER_FILES_VERIFIED',
                      total_bytes=sum(x['bytes'] for x in result['files']),
                      completed_at_utc=datetime.now(timezone.utc).isoformat())
    except Exception as error:
        response=getattr(error,'response',None)
        result.update(status='FIXED_TOKENIZER_FETCH_NOT_COMPLETED',error_type=type(error).__name__,
            http_status=getattr(response,'status_code',None),failed_file=locals().get('name'),
            no_automatic_login_or_account_switch=True)
        raw=traceback.format_exc().encode()
        with (destination/'fetch_error.txt').open('xb') as stream:
            stream.write(raw);stream.flush();os.fsync(stream.fileno())
        result['private_error_sha256']=hashlib.sha256(raw).hexdigest()
    with args.receipt.open('x',encoding='utf8') as stream:
        json.dump(result,stream,indent=2);stream.write('\n');stream.flush();os.fsync(stream.fileno())
    print(json.dumps(result))
    return 0 if result['status']=='ALL_FIVE_FIXED_TOKENIZER_FILES_VERIFIED' else 1


if __name__=='__main__':raise SystemExit(main())
