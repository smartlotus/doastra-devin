"""Build a prospective mounted-input revision from the sealed environment004."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil

from .environment import inside,read,sha,verify_packet
from .mounted_inputs import SCHEMA

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'.runtime/mx_kaggle_20261025/environment004/cold'
BASE_SHA='73efde64687000b94206fc8e3622ccc9e9bfdd6eda8ac2e22b80520dbfc8e40f'
READER='research/act_time_mix_20261021/formal_v1/inputs.py'
ADAPTER='research/mx_kaggle_20261025/mounted_inputs.py'
LAYOUT_SHA='84affd0750e08936663efec024ac77f0b98b678eb6b61c7ffd95291c1f9d4528'
OLD="        from .data_transport import verified_proof\n        verified_proof(provider,transport_proof)"
NEW="""        if transport_proof.get('schema') == 'mx.mounted-original-inputs.v1':
            from research.mx_kaggle_20261025.mounted_inputs import verified_proof
        else:
            from .data_transport import verified_proof
        verified_proof(provider,transport_proof)"""


def revise(raw):
    source=raw.decode('utf8')
    newline='\r\n' if '\r\n' in source else '\n'
    old=newline+OLD.replace('\n',newline);new=newline+NEW.replace('\n',newline)
    if source.count(old)!=1:raise ValueError('Expected one exact transport proof branch')
    revised=source.replace(old,new,1)
    ast.parse(revised)
    if revised.replace(new,old,1)!=source:raise ValueError('Unexpected scientific source revision')
    return revised.encode('utf8')


def prepare(output):
    verify_packet(BASE,BASE_SHA)
    output=Path(output).resolve();output.relative_to(ROOT/'.runtime')
    if output==BASE or output in BASE.parents or BASE in output.parents:
        raise ValueError('Independent mounted source output required')
    plan=read(BASE/'MX_ENVIRONMENT.json')
    output.mkdir(parents=True,exist_ok=False);cold=output/'cold';cold.mkdir()
    for name in plan['files']:
        dest=inside(cold,name);dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(inside(BASE,name),dest)
    reader=inside(cold,READER);original=reader.read_bytes()
    reader.write_bytes(revise(original))
    (cold/'MX_ORIGINAL_INPUTS.py').write_bytes(original)
    target=inside(cold,ADAPTER);target.parent.mkdir(parents=True,exist_ok=True)
    target.write_bytes((ROOT/ADAPTER).read_bytes())
    for name in ('expanded_archive.py','cloud_prepare.py','scientific_entry.py'):
        relative='research/mx_kaggle_20261025/'+name
        inside(cold,relative).write_bytes((ROOT/relative).read_bytes())
    layout_source=ROOT/'reports/mx_kaggle_20261025/TRAINING_TAR_LAYOUT_001.json'
    if sha(layout_source)!=LAYOUT_SHA:raise ValueError('Original training TAR layout differs')
    (cold/'MX_TRAINING_TAR_LAYOUT.json').write_bytes(layout_source.read_bytes())
    revision=dict(schema=SCHEMA,base_environment_plan_sha256=BASE_SHA,
        original_reader=dict(path=READER,sha256=hashlib.sha256(original).hexdigest()),
        revised_reader=dict(path=READER,sha256=sha(reader)),original_reader_copy='MX_ORIGINAL_INPUTS.py',
        replaced=OLD,replacement=NEW,scientific_contract_unchanged=True,
        operational_revision='Mounted descriptor, ordered archive ranges and all original asset bytes replace fresh Drive GET; original publication evidence remains mandatory',
        fresh_provider_GETs=0)
    plan.update(status='MX_MOUNTED_INPUT_ADAPTER_PREPARED_NOT_CLOUD_QUALIFIED',
        original_files_preserved=False,original_files_unchanged=96,original_files_explicitly_revised=1,
        mounted_transport_revision=revision,
        cloud_preparation=dict(seconds=1800,grace_seconds=10,whole_owned_tree=True,
            phases=['rebuild original training TAR','joint offline installation','stage original dataset','original input reader'],
            actual_cloud_execution=False,provider_stop_route_required=True),
        files={p.relative_to(cold).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(cold.rglob('*')) if p.is_file()},
        pending=['actual mounted input ready() check','joint Linux installation','same-runtime prefix',
                 'provider publication and stop/release integration','formal scientific work'])
    (cold/'MX_ENVIRONMENT.json').write_text(json.dumps(plan,indent=2)+'\n',encoding='utf8')
    verify_packet(cold,sha(cold/'MX_ENVIRONMENT.json'))
    receipt=dict(status=plan['status'],environment_plan_sha256=sha(cold/'MX_ENVIRONMENT.json'),
        base_environment_plan_sha256=BASE_SHA,revision=revision,original_colab_modified=False,
        model_loads=0,optimizer_updates=0,native_calls=0,formal_execution_admitted=False)
    (output/'PREPARED.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
    return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True)
    print(json.dumps(prepare(p.parse_args().output),indent=2))
