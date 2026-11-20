"""Stage the exact ACT backend/config/backbone for a future named mainline GPU.

No VM is allocated and no data or policy is loaded. The only behavioral change
to the supplied backend is retaining every completed cloud checkpoint generation.
"""
from pathlib import Path
import ast
import hashlib
import json
import shutil
import tarfile

ROOT=Path(__file__).resolve().parents[2]
DEPLOY=ROOT/'webhelp/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment'
SOURCE=Path('C:/Users/28389/Desktop/lerobot/so101-workspace')
DEST=ROOT/'.runtime/pusht_round2_20261020_v1/training_source'
REPORT=ROOT/'reports/pusht_round2_20261020_v1'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024**2),b''):h.update(block)
    return h.hexdigest()


def main():
    if DEST.exists():raise FileExistsError('Keep the earlier training source snapshot; no silent rebuild')
    package=DEST/'portable_unit';package.mkdir(parents=True)
    inherited={}
    for path in sorted((DEPLOY/'portable_unit').glob('*.py')):
        inherited[path.name]=sha(path);shutil.copyfile(path,package/path.name)
    original=(package/'train_worker.py').read_text()
    before='''            if not is_qualification:
                prune(run_dir/"checkpoints", identity)
'''
    after='''            # New cloud jobs retain every completed generation on Drive.
            # Local temporary-cache reclamation is a separate operation.
'''
    if original.count(before)==1:
        adjusted=original.replace(before,after)
        changes=['Disable automatic cloud checkpoint pruning only']
    elif original.count(before)==0:
        # The deployment owner may already have supplied the retain-all backend.
        # Reuse it byte-for-byte if the AST proves it does not call prune.
        adjusted=original
        changes=[]
    else:raise ValueError('Unexpected upstream checkpoint-save implementation')
    tree=ast.parse(adjusted)
    if any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='prune' for n in ast.walk(tree)):
        raise ValueError('New GPU worker must never delete completed cloud generations')
    if changes:
        (package/'train_worker.py').write_text(adjusted)
    config=SOURCE/'work/outputs/01-new-stage/training/act/checkpoints_2026-08-27_23-14/final_model/config.json'
    backbone=SOURCE/'cache/torch/hub/checkpoints/resnet18-f37072fd.pth'
    assets=DEST/'model_assets';assets.mkdir()
    shutil.copyfile(config,assets/'config.json');shutil.copyfile(backbone,assets/backbone.name)
    assert sha(config)==sha(assets/'config.json') and sha(backbone)==sha(assets/backbone.name)
    # The capsule/RNG/update/sampler implementations remain exact source copies;
    # the real new-GPU two-process test is still required after data acceptance.
    for path in sorted(package.glob('*.py')):
        ast.parse(path.read_text())
        if path.name!='train_worker.py' or not changes:assert sha(path)==inherited[path.name]
    result=dict(status='SOURCE_AND_BACKBONE_STAGED_NO_GPU_NO_TRAINING',
        upstream_directory=str(DEPLOY.relative_to(ROOT)),
        exact_upstream_sha256=inherited,changes=changes,
        unchanged=['ACT architecture/update/AdamW/loss/scalerFP32off/sampler/normalization/full-stateRNGrestore'],
        cloud_generation_retention='ALL_COMPLETED_GENERATIONS',
        assets=[dict(path=p.relative_to(DEST).as_posix(),bytes=p.stat().st_size,sha256=sha(p))
                for p in sorted(DEST.rglob('*')) if p.is_file()],
        provenance=dict(config=str(config),backbone=str(backbone),originals_modified=False),
        formal_models=0,formal_updates=0,actual_GPU_qualification='NOT_RUN',
        required_next='Complete96same-sourcequalifieddataset,bindactualfiniteCU/runtimebudget,thenrealGPUrestorequalification')
    with (DEST/'SOURCE_MANIFEST.json').open('x') as f:json.dump(result,f,indent=2)
    archive=DEST.parent/'pusht_act_training_source_v1.tar'
    with tarfile.open(archive,'x') as tf:
        for path in sorted(DEST.rglob('*')):
            if path.is_file():tf.add(path,arcname=path.relative_to(DEST).as_posix(),recursive=False)
    result['source_archive']=dict(path=str(archive.relative_to(ROOT)),bytes=archive.stat().st_size,sha256=sha(archive))
    with (REPORT/'TRAINING_SOURCE_PREPARATION.json').open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps({k:result[k] for k in ('status','changes','source_archive','actual_GPU_qualification')},indent=2))


if __name__=='__main__':main()
