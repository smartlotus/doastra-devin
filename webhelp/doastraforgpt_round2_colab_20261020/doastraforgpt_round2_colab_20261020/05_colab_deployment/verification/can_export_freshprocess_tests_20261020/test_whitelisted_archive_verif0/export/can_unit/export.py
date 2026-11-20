"""Local portable whitelist export of already qualified Can arrays, not training."""
import argparse
from pathlib import Path
import json
import shutil
import tarfile
import time
from portable_unit.manifest import atomic,digest,inside,read,relative,sha,verify
from .dataset import verify_visual

RESERVED={"manifest.json","can_data_contract.json"}


def assets(m):
    """Use only declared legal arrays and the exact native qualification receipt."""
    items={}
    for row in m["episodes"]:
        for item in row["files"].values():
            name=item["path"];p=relative(name)
            if p.suffix!=".npy":raise ValueError("Can features must be safe NPY arrays")
            if name in items and items[name]!=(item["bytes"],item["sha256"]):
                raise ValueError("Conflicting feature identity at shared path")
            items[name]=(item["bytes"],item["sha256"])
    q=m["qualification"];name=q["receipt_path"]
    if relative(name).suffix!=".json" or name in items:
        raise ValueError("Separate native qualification JSON required")
    items[name]=(None,q["receipt_sha256"])
    for name in items:
        p=relative(name)
        if name in RESERVED or p.parts[0] in ("can_unit","portable_unit"):
            raise ValueError("Data/receipt path collides with immutable bundle source")
    return items


def verify_bundle(root):
    root=Path(root).resolve()
    outer=verify(root)
    if outer.get("line_id")!="branch3_can" or outer.get("bundle_kind")!="qualified_can_arrays_only":
        raise ValueError("Not a Can legal-array data bundle")
    m=read(inside(root,outer["can_data_contract"]))
    if m["contract_id"]!=outer["data_contract_id"]:raise ValueError("Can inner/outer contract mismatch")
    index={a["relative_path"]:a["sha256"] for a in outer["assets"]}
    for package in (Path(__file__).parent,Path(__import__("portable_unit.manifest",fromlist=["x"]).__file__).parent):
        for source in package.glob("*.py"):
            if index.get(package.name+"/"+source.name)!=sha(source):
                raise ValueError("Executing package differs from frozen export; run from the archive")
    result=verify_visual(root,m)
    return dict(result,outer_contract_id=outer["contract_id"],data_contract_id=m["contract_id"],
                formal_training_ready=False,can_model_recipe_frozen=m.get("training_recipe") is not None)


def build(source,contract,output):
    started=time.monotonic()
    source,contract,output=Path(source).resolve(),Path(contract).resolve(),Path(output).resolve()
    archive=output.with_suffix(".tar.xz")
    if output.exists() or archive.exists() or output==source or source in output.parents:
        raise FileExistsError("Explicit new export outside the input directory required")
    m=read(contract)
    # Native/data qualification is checked before creating any output files.
    verified=verify_visual(source,m)
    whitelist=assets(m)
    required=0
    for name,(size,expected) in whitelist.items():
        path=inside(source,name)
        if not path.is_file() or sha(path)!=expected or (size is not None and path.stat().st_size!=size):
            raise ValueError("Whitelist source drift")
        required+=path.stat().st_size
    if required>4*1024**3:raise ValueError("Explicit4GiBCandataexportcap exceeded")
    parent=next(p for p in output.parents if p.exists())
    if shutil.disk_usage(parent).free<2*required+1024**3:raise ValueError("Insufficient copy/archive reserve")
    source_contract_bytes=contract.read_bytes()
    output.mkdir(parents=True)
    for name,(size,expected) in whitelist.items():
        original=inside(source,name);target=inside(output,name)
        target.parent.mkdir(parents=True,exist_ok=True)
        with original.open("rb") as src,target.open("xb") as dst:shutil.copyfileobj(src,dst,1024**2)
        if sha(target)!=expected or sha(original)!=expected:raise ValueError("Source/copy drift; no committed export")
        if time.monotonic()-started>600:raise TimeoutError("Canexport600swallcap; retainpartial without readyclaim")
    if contract.read_bytes()!=source_contract_bytes:raise ValueError("Data contract changed during export")
    with (output/"can_data_contract.json").open("xb") as f:f.write(source_contract_bytes)
    base=Path(__file__).resolve().parents[1]
    code=[(p,"can_unit/"+p.name) for p in (base/"can_unit").glob("*.py")]
    code += [(base/"portable_unit"/name,"portable_unit/"+name) for name in ("manifest.py","__init__.py")]
    for original,name in code:
        target=inside(output,name);target.parent.mkdir(exist_ok=True)
        with original.open("rb") as src,target.open("xb") as dst:shutil.copyfileobj(src,dst)
    files=[p for p in sorted(output.rglob("*")) if p.is_file()]
    outer=dict(schema="doastra.round2.portable.v1",status="LEGAL_CAN_ARRAY_EXPORT_NOT_TRAINING_QUALIFIED",
        bundle_kind="qualified_can_arrays_only",line_id="branch3_can",can_data_contract="can_data_contract.json",
        data_contract_id=m["contract_id"],raw_source_sha256=m["source"]["raw_sha256"],
        train=180,validation=20,base45=45,raw_simulator_state_exported=False,model_weights_exported=False,
        assets=[dict(relative_path=p.relative_to(output).as_posix(),size_bytes=p.stat().st_size,sha256=sha(p)) for p in files])
    outer["contract_id"]=digest(outer);atomic(output/"manifest.json",outer)
    verify(output);verify_visual(output,m)
    with tarfile.open(archive,"x:xz",preset=1) as tf:
        for path in sorted(output.rglob("*")):
            if path.is_file():tf.add(path,arcname=path.relative_to(output).as_posix(),recursive=False)
    if time.monotonic()-started>600:raise TimeoutError("Canexport600scap; retainarchivewithoutCOMMITTED")
    receipt=dict(status="LOCAL_CAN_LEGAL_ARRAY_EXPORT_COMMITTED_CLOUD_EXECUTION_NOT_RUN",
        archive=str(archive),bytes=archive.stat().st_size,sha256=sha(archive),contract_id=outer["contract_id"],
        data_contract_id=m["contract_id"],assets=len(files),train=180,validation=20,base45=45,
        elapsed_s=time.monotonic()-started,native_calls=0,model_calls=0,formal_training_ready=False,
        license_scope="Localexportonly;noassetredistributionorremoteuploadperformed")
    atomic(archive.with_name(archive.name+".COMMITTED.json"),receipt)
    return receipt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    build_parser=sub.add_parser("build")
    for name in ("source","contract","output"):build_parser.add_argument("--"+name,type=Path,required=True)
    verify_parser=sub.add_parser("verify");verify_parser.add_argument("--root",type=Path,required=True)
    args=p.parse_args()
    result=build(args.source,args.contract,args.output) if args.mode=="build" else verify_bundle(args.root)
    print(json.dumps(result,indent=2))


if __name__=="__main__":main()
