"""Prepare a portable diagnostic payload offline; never allocate a runtime."""
from pathlib import Path
import argparse
import hashlib
import json
import tarfile

from scripts.colab_cli_20261020.saved_timing_native import digest, sha
from research.pusht_pool_a160_20261021_v1.common import read, require, write

ROOT=Path(__file__).resolve().parents[2]


def build(contract_path,package,output,receipt):
    contract_path,package,output,receipt=[Path(p).resolve() for p in
                                        (contract_path,package,output,receipt)]
    for p in (contract_path,package,output,receipt): p.relative_to(ROOT)
    require(not output.exists() and not receipt.exists(), 'Use new immutable bundle/output receipt')
    c=read(contract_path)
    require(c['contract_id']==digest({k:v for k,v in c.items() if k!='contract_id'}), 'Contract drift')
    files={}
    for relative,expected in c['package_inputs'].items():
        path=package/relative
        path.resolve().relative_to(package.resolve())
        require(path.is_file() and not path.is_symlink() and sha(path)==expected,'Frozen package input changed')
        files['fixture_package/'+relative]=path.read_bytes()
    closure=['scripts/colab_cli_20261020/saved_timing_native.py',
             'research/__init__.py','research/matched_labeler/__init__.py',
             'research/matched_labeler/packet.py',
             'research/pusht_pool_a160_20261021_v1/__init__.py',
             'research/pusht_pool_a160_20261021_v1/common.py']
    for relative in closure: files[relative]=(ROOT/relative).read_bytes()
    require(hashlib.sha256(files[closure[0]]).hexdigest()==c['diagnostic_source_sha256'],
            'Prospective diagnostic source differs')
    require(files['research/matched_labeler/packet.py']==files['fixture_package/pusht_r2/packet.py'],
            'Portable parser differs from frozen original')
    files['DIAGNOSTIC_CONTRACT.json']=Path(contract_path).read_bytes()
    files['NATIVE_ENVIRONMENT_ARCHIVE.json']=(ROOT/'reports/pusht_pool_a160_20261021_v1/attempt002/NATIVE_ENVIRONMENT_ARCHIVE.json').read_bytes()
    # No credentials, authorization placeholder, model weights, optimizer state
    # or automatic launch/controller is included in this preparatory payload.
    require(sum(map(len,files.values()))<32*1024**2,'Finite32MiB source-payload cap')
    manifest=dict(status='PORTABLE_INPUT_PREPARED_NOT_EXECUTABLE_WITHOUT_AUTHORIZATION_AND_LIFECYCLE',
        contract_id=c['contract_id'],assets=[dict(path=k,bytes=len(v),sha256=hashlib.sha256(v).hexdigest())
            for k,v in sorted(files.items())],
        invocation='PYTHONPATH=<bundle> python -B -m scripts.colab_cli_20261020.saved_timing_native run '
            '--package <bundle>/fixture_package --contract <bundle>/DIAGNOSTIC_CONTRACT.json '
            '--authorization <actual-new-authorized-scope.json> --output <new-run-output>',
        included_authority=False,native_calls=0,cloud_allocations=0,
        missing='External finite deployment/cost/deadline/persistence/release controller and actual new resource authorization')
    files['BUNDLE_MANIFEST.json']=(json.dumps(manifest,indent=2)+'\n').encode()
    output.parent.mkdir(parents=True,exist_ok=True)
    import io
    with tarfile.open(output,'x') as tf:
        for name,body in sorted(files.items()):
            item=tarfile.TarInfo(name);item.size=len(body);item.mode=0o644
            tf.addfile(item,io.BytesIO(body))
    with tarfile.open(output) as tf:
        require({m.name for m in tf.getmembers()}==set(files),'Bundle inventory differs')
        for name,body in files.items():
            require(tf.extractfile(name).read()==body,'Archive member readback differs')
    result=dict(status='PORTABLE_BUNDLE_BYTES_VERIFIED_NO_NATIVE_OR_CLOUD',
        archive=output.relative_to(ROOT).as_posix(),bytes=output.stat().st_size,sha256=sha(output),
        contract_id=c['contract_id'],files=len(files),native_calls=0,cloud_allocations=0,
        missing=manifest['missing'])
    write(receipt,result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('contract','package','output','receipt'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();print(json.dumps(build(a.contract,a.package,a.output,a.receipt)))


if __name__=='__main__':main()
