"""Prepare a small real deployment-input package without model weights."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from .driver import sha,write


def build(source_data,output,stats_manifest=None):
    import numpy as np
    from research.pusht_act_pool_20261021.portable_unit.dataset_adapter import Dataset
    source_data=Path(source_data).resolve();output=Path(output).resolve()
    if output.exists(): raise FileExistsError('Fresh package required')
    root=Path(__file__).resolve().parents[2]
    output.relative_to(root/'reports/act_time_20261021')
    manifest=json.loads((source_data/'manifest.json').read_text())
    if len(manifest['episodes'])!=1 or manifest['episodes'][0]['root']!=2036103000:
        raise ValueError('Exact existing engineering root required')
    episode=manifest['episodes'][0]
    if not episode['label_qualified'] or episode['steps']<8: raise ValueError('Qualified real observations required')
    if stats_manifest is not None:
        historical=json.loads(Path(stats_manifest).read_text(encoding='utf8'))
        manifest['stats']=historical['stats']
    ds=Dataset(source_data,manifest,[episode['id']]);batch=ds.batch_numpy([(0,t) for t in range(8)])
    observations={k:v for k,v in batch.items() if k.startswith('observation.')}
    output.mkdir(parents=True)
    np.savez_compressed(output/'inputs.npz',**observations)
    for name in ('serving.py','driver.py'):
        dest=output/'research/act_time_20261021'/name;dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(Path(__file__).parent/name,dest)
    for name in ('vendor_act.py',):
        src=root/'research/pusht_act_pool_20261021/portable_unit'/name
        dest=output/src.relative_to(root);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dest)
    assets=[dict(path=p.relative_to(output).as_posix(),bytes=p.stat().st_size,sha256=sha(p))
            for p in sorted(output.rglob('*')) if p.is_file()]
    stats=manifest['stats'];canonical=json.dumps(stats,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    case=dict(scope='ENGINEERING_SERVING_ONLY_NOT_FORMAL96',input_episode=episode['id'],input_root=episode['root'],
        source_manifest_sha256=sha(source_data/'manifest.json'),anchors=list(range(8)),
        stats=stats,stats_sha256=hashlib.sha256(canonical.encode()).hexdigest(),action_stats=stats['action'],
        normalization_scope='HISTORICAL24_NOT_NEW_BASE24' if stats_manifest else 'ONE_ROOT_DIAGNOSTIC_NOT_BASE24',
        normalization_source_sha256=sha(stats_manifest) if stats_manifest else sha(source_data/'manifest.json'),
        action_units='absolute XY metres',
        optimizer_updates=0,formal_models=0,native_episodes=0,assets=assets)
    write(output/'CASE.json',case)
    archive=output.with_suffix('.tar')
    with tarfile.open(archive,'x') as tar:
        for path in sorted(output.rglob('*')):
            if path.is_file():tar.add(path,arcname=path.relative_to(output).as_posix(),recursive=False)
    clean=output.parent/(output.name+'_relocated')
    clean.mkdir()
    with tarfile.open(archive) as tar:tar.extractall(clean,filter='data')
    proc=subprocess.run([sys.executable,'-B','-m','research.act_time_20261021.driver','preflight','--root',str(clean)],
                        cwd=clean,capture_output=True,text=True,timeout=60)
    if proc.returncode: raise RuntimeError(proc.stderr)
    return dict(status='FINAL_ARCHIVE_FRESH_ROOT_PRODUCTION_INPUT_PASS',archive=str(archive),bytes=archive.stat().st_size,
        sha256=sha(archive),relocated_root=str(clean),production=json.loads(proc.stdout),stats_sha256=case['stats_sha256'],
        limitation='No checkpoint supplied/loaded; only actual input, configuration and file closure initialized')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--receipt',type=Path,required=True);p.add_argument('--stats-manifest',type=Path)
    a=p.parse_args();result=build(a.data,a.output,a.stats_manifest);write(a.receipt,result)
    print(json.dumps(result))
