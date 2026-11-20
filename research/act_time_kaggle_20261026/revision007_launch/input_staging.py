"""Root-only private006 input; reuses original one-call/full-byte staging engine."""
import argparse
import json
from pathlib import Path
import time
import types
from research.act_time_kaggle_20261026.revision004 import input_staging as engine
from research.act_time_kaggle_20261026.revision005.windows_store_bridge import dependency_check

ROOT=Path(__file__).resolve().parents[3]
STATE=ROOT/'.runtime/act_time_kaggle_20261026/prospective006_input_staging'
REF='lotus30/acttime-prospective006-private'
BOOTSTRAP_SHA='3b4a4753d80d4b71bacb2661001cf2b719cc02147a4cdcd5af625e2ef09b6eb4'
BOOTSTRAP_BYTES=450
BOOTSTRAP_EXPIRY=1792996966.045972
def payload(kind,access=None):
    if kind!='private':raise ValueError('Only new private input; source embedded in notebook')
    path=Path(access).resolve()
    if path.is_symlink():raise ValueError('Symlink input forbidden')
    engine.protect(path.parent,verify=True)
    if engine.file_sha(path)!=BOOTSTRAP_SHA or path.stat().st_size!=BOOTSTRAP_BYTES:raise ValueError('Root bootstrap differs')
    expiry=engine.credential(path,BOOTSTRAP_SHA,time.time()+1200)['expires_at_epoch']
    if expiry!=BOOTSTRAP_EXPIRY:raise ValueError('Original root expiry differs')
    return path,BOOTSTRAP_SHA,expiry
def admission():
    receipt=engine.read(STATE/'private/READBACK.json')
    if (receipt.get('expires_at_epoch')!=BOOTSTRAP_EXPIRY or receipt['files']['access.json']['sha256']!=BOOTSTRAP_SHA
        or receipt.get('full_byte_readback_verified') is not True):raise ValueError('Actual readback required')
    value=dict(schema='acttime.prospective006.private-input-readback.v1',datasets={REF:receipt})
    target=STATE/'ADMISSION.json'
    if target.exists():
        if engine.read(target)!=value:raise ValueError('Immutable admission differs')
    else:engine.durable_new(target,value)
    return str(target)
def configure():
    # Process-local routes; CPU004/005 sources, receipts and global claims unchanged.
    engine.STATE=STATE;engine.TARGETS={'private':(REF,'access.json')}
    engine.host=types.SimpleNamespace(BASE=STATE,check=lambda unused:None)
    engine.payload=payload;engine.admission=admission
def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['private-create-once','private-readback'])
    for name in ('access','staging','readback','temporary'):parser.add_argument('--'+name)
    args=parser.parse_args()
    try:
        configure()
        if args.command=='private-create-once':
            if not all((args.access,args.staging,args.readback,args.temporary)):raise ValueError('Explicit protected locations required')
            payload('private',args.access)
        dependency_check()
        from research.kaggle_adapter_20261024.account import authenticated_api
        with engine.quiet():api=authenticated_api()
        result=(engine.create_once(api,'private',args.staging,args.readback,args.temporary,args.access)
                if args.command=='private-create-once' else engine.readback(api,'private'))
        print(json.dumps(result));return 0
    except BaseException as exc:
        print(json.dumps(dict(status='STOP_NO_MUTATION_RETRY',error_type=type(exc).__name__)));return 1
if __name__=='__main__':raise SystemExit(main())
