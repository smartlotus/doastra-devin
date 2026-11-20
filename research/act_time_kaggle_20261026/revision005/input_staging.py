"""CPU005 source-only staging; reuse pinned actual private004 readback proof."""
import argparse
import json
from pathlib import Path
import time

from research.act_time_kaggle_20261026.revision004 import input_staging as engine
from research.act_time_kaggle_20261026.revision005 import host
from research.act_time_kaggle_20261026.revision005.windows_store_bridge import dependency_check

STATE = host.ROOT/'.runtime/act_time_kaggle_20261026/cpu005_input_staging'
SOURCE_SHA = 'cec5866b54b6247ba18b74c92e31af33b55329ae8e6d3f7e09522263a19c9af7'
PRIVATE_RECEIPT = host.ROOT/'.runtime/act_time_kaggle_20261026/cpu004_input_staging/private/READBACK.json'
PRIVATE_RECEIPT_SHA = 'e87bc7304185c77c70a6ef04b3fb224d496dac094a36fd9385f753d6ccdafd46'


def configure():
    # Process-local engine routing. No changes to004 sources, state or claims.
    engine.host = host
    engine.STATE = STATE
    engine.SOURCE_SHA = SOURCE_SHA
    engine.TARGETS = {'source': (host.SOURCE_DATASET,'source_bundle.json')}
    engine.admission = lambda: None


def admission(api):
    host.check(host.BASE)
    if engine.file_sha(PRIVATE_RECEIPT) != PRIVATE_RECEIPT_SHA:
        raise ValueError('Actual private004 readback receipt differs')
    private = engine.read(PRIVATE_RECEIPT)
    if (private.get('version') != 1 or private.get('private') is not True
            or private.get('full_byte_readback_verified') is not True
            or set(private.get('files',{})) != {'access.json'}
            or private.get('expires_at_epoch',0) < time.time()+600):
        raise ValueError('Original private004 proof/lifetime insufficient; no restage')
    source = engine.read(STATE/'source/READBACK.json')
    if (source.get('version') != 1 or source.get('private') is not True
            or source.get('full_byte_readback_verified') is not True
            or set(source.get('files',{})) != {'source_bundle.json'}
            or source['files']['source_bundle.json']['sha256'] != SOURCE_SHA):
        raise ValueError('Actual source005 full byte proof required')
    with engine.quiet():
        if engine.metadata(api,host.PRIVATE_DATASET) != dict(private=True,version=1):
            raise ValueError('Private004 metadata changed')
        if engine.indexed_files(api,host.PRIVATE_DATASET+'/1') != {'access.json':private['files']['access.json']['bytes']}:
            raise ValueError('Private004 index changed')
    result=dict(schema='acttime.cpu005.private-input-readback.v1',
                datasets={host.SOURCE_DATASET:source,host.PRIVATE_DATASET:private})
    path=STATE/'ADMISSION.json'
    if path.exists():
        if engine.read(path)!=result: raise ValueError('Immutable admission differs')
    else: engine.durable_new(path,result)
    return dict(status='SOURCE005_READBACK_AND_ORIGINAL_PRIVATE004_PROOF_BOUND',
                admission=str(path),private_receipt_sha256=PRIVATE_RECEIPT_SHA)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['source-create-once','source-readback'])
    p.add_argument('--staging');p.add_argument('--readback');p.add_argument('--temporary')
    args=p.parse_args()
    try:
        configure();engine.payload('source')
        if args.command=='source-create-once' and not all((args.staging,args.readback,args.temporary)):
            raise ValueError('Independent new protected locations required')
        dependency_check()
        from research.kaggle_adapter_20261024.account import authenticated_api
        with engine.quiet(): api=authenticated_api()
        if args.command=='source-create-once':
            result=engine.create_once(api,'source',args.staging,args.readback,args.temporary)
        else:
            result=engine.readback(api,'source')
            if result['status']=='PRIVATE_VERSION1_FULL_BYTES_VERIFIED': result=admission(api)
        print(json.dumps(result));return 0
    except BaseException as exc:
        print(json.dumps(dict(status='STOP_NO_RETRY',error_type=type(exc).__name__)));return 1


if __name__=='__main__': raise SystemExit(main())
