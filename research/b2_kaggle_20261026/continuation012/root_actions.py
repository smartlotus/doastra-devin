"""Root CLI: unchanged 011 provider/lifecycle plus local 012 late-binding check."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time
import prepare

ROOT=prepare.ROOT
sys.path.insert(0,str(ROOT))

def actions():
    # Original actions deliberately receive this successor's prepare interface.
    spec=importlib.util.spec_from_file_location('b2_011_actions',ROOT/'research/b2_kaggle_20261026/launch011/root_actions.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.prepare=prepare
    return module


def assemble(base,snapshot,receipts,destination,now=None):
    """No ticket creation: validate actual caller inputs before immutable publish.

    Original host_envelope verifies both source brackets; original admission
    checks owner, grants, deadlines and 512MiB cap before any upload.
    """
    base=Path(base);destination=Path(destination).resolve()
    destination.relative_to(prepare.OUT.resolve())
    a=actions();a.check(base)
    builder=prepare.consume.load_frozen_builder();binding=builder.binding
    intent=prepare.read(base/'INTENT.json')
    value=binding.host_envelope(intent,lifecycle=base/'lifecycle',snapshot=prepare.read(snapshot),
        notebook=base/'notebook.ipynb',receipts=prepare.read(receipts))
    destination.mkdir(parents=True,exist_ok=False)
    old=binding.load_old(prepare.OLD)
    receipt_dir=destination/'receipts';receipt_dir.mkdir()
    checked_at=time.time() if now is None else now
    config,mount=binding.bind(old,intent,value,receipt_dir,checked_at)
    _,deadline=old.admission(config,prepare.read(prepare.OLD/'ASSETS.json'),checked_at,mount=mount)
    binding.write(destination/'ENVELOPE.json',value)
    result=dict(status='LOCAL_ACTUAL_INPUT_ADMISSION_CHECKED_NOT_PUBLISHED',checked_epoch=checked_at,
        remaining_seconds=deadline-checked_at,required_seconds=old.SCIENCE_REQUIRED,
        envelope_sha256=prepare.sha(destination/'ENVELOPE.json'),provider_calls=0)
    binding.write(destination/'CHECK.json',result)
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['check','create-once','readback','submit-once','assemble'])
    p.add_argument('--base',required=True);p.add_argument('--snapshot');p.add_argument('--receipts');p.add_argument('--destination')
    args=p.parse_args();a=actions()
    if args.command=='check':result=a.check(args.base)
    elif args.command=='assemble':
        if not all((args.snapshot,args.receipts,args.destination)):p.error('assemble requires snapshot, receipts, destination')
        result=assemble(args.base,args.snapshot,args.receipts,args.destination)
    else:
        from research.kaggle_adapter_20261024.account import authenticated_api
        api=authenticated_api();e=a.engine(args.base)
        result=e.create_once(api) if args.command=='create-once' else e.input_readback(api) if args.command=='readback' else a.submit_once(api,args.base)
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
