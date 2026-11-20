"""Exact native-qualification cloud transfer;full archive audit precedes upload."""
import base64
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import signal
import sys
import tempfile
import zlib

from native_artifact_validate import audit_archive,indexed,RESULT,identity
import native_qualification
import sequence_protocol

BASE_SHA256='bc42826b1f0eb6b452969d612d3f0e5cca178971e92559a13357f27ff8a3260a'


def load_base(path=None):
    path=Path(path) if path else Path(__file__).with_name('ab_a_transfer_base.py')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=BASE_SHA256:raise RuntimeError('Native archive transport source differs')
    spec=importlib.util.spec_from_file_location('ab_a_native_exact_transport',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def parse_spec(raw,base):
    base.require(len(raw.encode())<=256*1024,'native_transfer_spec_too_large');spec=json.loads(raw)
    base.require(type(spec)is dict and set(spec)=={'source_url','upload_url','drive_access_token','drive_expiry_epoch',
        'archive','folder_id','drive_file_id','run_id','prep','compact_results','expected_spec'},'invalid_native_transfer_spec')
    run=spec['run_id'];base.require(re.fullmatch(r'ab_a_next_a2_native_20[0-9]{6}_[0-9]{3}',run),'invalid_native_run')
    manifest=indexed(spec['archive'],run);expected=spec['expected_spec'];original=dict(expected);binding=original.pop('binding')
    base.require(expected['run_id']==run and expected['mode']=='A2_NATIVE_QUALIFICATION' and expected['active_seconds']==1500
        and binding==identity(original) and expected['limits']['controls']==288 and expected['limits']['active_queries']==24
        and expected['limits']['restores']==40 and expected['limits']['optimizer_updates']==0,'invalid_expected_native_scope')
    for name,module in [('native_qualification.py',native_qualification),('sequence_protocol.py',sequence_protocol)]:
        base.require(hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()==expected['modules'][name],
            'native_archive_comparison_source_differs')
    for key in ('folder_id','drive_file_id'):
        base.require(isinstance(spec[key],str) and base.DRIVE_ID.fullmatch(spec[key]),'invalid_drive_id')
    base.require(spec['folder_id']=='1XWBGBjWPqo_SyZlBAwtydT64SkxUn4am' and spec['drive_file_id']!=spec['folder_id'],'wrong_native_destination')
    base.require(isinstance(spec['drive_access_token'],str) and re.fullmatch('[A-Za-z0-9._~+/=-]{20,4096}',spec['drive_access_token']), 'invalid_drive_access_token')
    expiry=spec['drive_expiry_epoch'];base.require(type(expiry)in (int,float) and math.isfinite(expiry),'invalid_drive_expiry');base.require_access(spec)
    prep=spec['prep'];base.require(set(prep)=={'ref','kernel_id','version','provider_status','source_sha256','run_id','automatic_replay','compact_names','archive'},'invalid_native_compute')
    base.require(prep['ref']=='lotus30/doastra-ab-a-next-a2-native-'+run.removeprefix('ab_a_next_a2_native_').replace('_','-')
        and prep['run_id']==run and type(prep['kernel_id'])is int and prep['kernel_id']>0 and prep['version']==1
        and prep['provider_status']=='COMPLETE' and re.fullmatch('[a-f0-9]{64}',prep['source_sha256'])
        and prep['automatic_replay'] is False and prep['compact_names']==[RESULT]
        and prep['archive']=={k:spec['archive'][k] for k in ('name','bytes','sha256')}
        and spec['compact_results']==[manifest[RESULT]],'native_compute_identity_differs')
    base.source_endpoint(spec['source_url']);endpoint=base.endpoint(spec['upload_url'])
    base.require(endpoint.hostname==base.DRIVE_HOST and endpoint.path=='/upload/drive/v3/files'
        and len(base.parse_qs(endpoint.query).get('upload_id',[]))==1,'invalid_native_upload_session')
    return spec


def transfer(spec,opener,base):
    with tempfile.TemporaryDirectory(prefix='ab-a-next-native-transfer-') as temporary:
        path=Path(temporary)/'archive.tar.gz'
        with base.source_response(opener,spec['source_url']) as response,path.open('xb') as target:base.verify_body(response,spec['archive'],target)
        audit=audit_archive(path,spec['archive'],spec['expected_spec'])
        base.upload_archive(opener,spec,path);base.readback(opener,spec)
    uploaded={k:spec['archive'][k] for k in ('name','bytes','sha256')};uploaded.update(file_id=spec['drive_file_id'],provider_readback='FULL_BYTE_SHA256_PASS')
    return dict(schema='cloud-direct-write-v1',status='FULL_BYTE_SHA256_PASS',run_id=spec['run_id'],compute=spec['prep'],
        folder_id=spec['folder_id'],archive=spec['archive'],uploaded=uploaded,intended_file_id=spec['drive_file_id'],
        compact_results=spec['compact_results'],native_archive_audit=audit,scientific_calls=0,automatic_replay=False)


def main():
    try:
        base=load_base();signal.signal(signal.SIGALRM,base.deadline);signal.alarm(base.WALL_SECONDS)
        compressed=base64.b64decode(os.environ.pop('AB_A_TRANSFER_SPEC',''),validate=True)
        decoder=zlib.decompressobj();raw=decoder.decompress(compressed,256*1024+1)
        base.require(decoder.eof and not decoder.unused_data and len(raw)<=256*1024,'invalid_compressed_native_transfer')
        spec=parse_spec(raw.decode(),base);result=transfer(spec,base.build_opener(base.NoRedirect()),base)
    except Exception:
        print('AB_A_NATIVE_TRANSFER_FAILED invalid_input_or_transport_failure',file=sys.stderr,flush=True);return 1
    finally:
        if hasattr(signal,'SIGALRM'):signal.alarm(0)
    print('AB_A_TRANSFER_RECEIPT '+json.dumps(result,separators=(',',':')),flush=True);return 0


if __name__=='__main__':raise SystemExit(main())
