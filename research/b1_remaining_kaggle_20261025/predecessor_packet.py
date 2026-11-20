"""Package an actually committed predecessor; never invent future acceptance."""
import argparse
import json
from pathlib import Path
import shutil

from research.pusht_formal_act_20261024.portable_unit.manifest import atomic,read,sha,digest
from .prepare_unit import ROOT,source_bundle
from .predecessor_input import bind
from .segment_controller import load,next_unit


def package(prepared,controller,accepted,destination):
    prepared,accepted,destination=Path(prepared),Path(accepted),Path(destination)
    if destination.exists():raise FileExistsError('Packet is immutable; reconcile existing destination')
    binding=read(prepared/'BINDING.json');unit=binding['unit']
    contract=read(ROOT/'.runtime/b1_remaining_kaggle_20261025/original_inputs001/cubeplace_contract.json')
    prefix=read(ROOT/'reports/b1_remaining_kaggle_20261025/COMPLETED_PREFIX_001.json')
    state=load(controller)
    if (unit['fresh_initialization'] or next_unit(controller,contract=contract,prefix=prefix)!=unit
            or sha(prepared/'notebook.ipynb')!=binding['notebook_sha256']
            or binding['runtime_revision_sha256']!=source_bundle()[3]
            or state['runtime_revision_sha256']!=binding['runtime_revision_sha256']):
        raise ValueError('Exact prepared next training unit required')
    receipt_path=accepted/'B1_PREDECESSOR_ACCEPTANCE.json';capsule=accepted/'state.pt'
    predecessor=bind(receipt_path,capsule,unit,binding['runtime_revision_sha256'])
    receipt=read(receipt_path);pin=binding['predecessor'];committed=state['committed_units'][-1]
    if (predecessor['source_acceptance_sha256']!=pin['receipt_sha256']
            or predecessor['capsule_sha256']!=pin['capsule_sha256']
            or receipt['provider']!=pin['provider']
            or digest(receipt)!=committed['receipt_sha256']
            or receipt['archive_sha256']!=committed['archive_sha256']):
        raise ValueError('Prepared/controller accepted predecessor differs')
    files={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in (receipt_path,capsule)}
    value=dict(schema='b1.predecessor-input.v1',role='ACCEPTED_B1_PREDECESSOR',files=files,
        successor_unit=unit,predecessor_unit=unit['restore_from'],runtime_revision_sha256=binding['runtime_revision_sha256'],
        predecessor=pin,private=True,version=1,automatic_replay=False,model_input_admitted=False)
    value['packet_id']=digest(value)
    name='b1-prev-'+unit['restore_from'].replace('seed','s').replace('_','-').replace('/','-')+'-'+value['packet_id'][:10]
    value['dataset_ref']='lotus30/'+name
    destination.mkdir(parents=True,exist_ok=False)
    for path in (receipt_path,capsule):
        with path.open('rb') as src,(destination/path.name).open('xb') as dst:shutil.copyfileobj(src,dst)
        if sha(destination/path.name)!=files[path.name]['sha256']:raise ValueError('Copied predecessor differs')
    atomic(destination/'PACKET.json',value)
    atomic(destination/'dataset-metadata.json',dict(title=name,id=value['dataset_ref'],licenses=[dict(name='CC0-1.0')]))
    return value


def main():
    p=argparse.ArgumentParser()
    for name in ('prepared','controller','accepted','destination'):p.add_argument('--'+name,required=True)
    a=p.parse_args();value=package(a.prepared,a.controller,a.accepted,a.destination)
    print(json.dumps({'status':'PACKAGED_NOT_UPLOADED','packet_id':value['packet_id'],'dataset_ref':value['dataset_ref']}))


if __name__=='__main__':main()
