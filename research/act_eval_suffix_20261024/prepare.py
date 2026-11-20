"""Stage the exact original four-model inputs plus prospective suffix consumers."""
from pathlib import Path
import shutil
import subprocess
import sys
from .deployment import MODULES,sources
from .continuation import validate
from research.pusht_formal_eval_20261024.ledger import read,file_sha,durable_new,digest
from research.pusht_formal_eval_20261024.source_stage import closure
from research.pusht_formal_eval_20261024.prepare_packet import prepare as seal
from research.pusht_dataset192_cloud_20261022.common import unpack

ROOT=Path(__file__).resolve().parents[2]
ORIGINAL_PACKET='93af424661b999e6d7bdf415063a364f74fb2cf33aacebf5bfd3b3c5918ac55b'


def reference(base,path):
    return dict(path=path.relative_to(base).as_posix(),bytes=path.stat().st_size,sha256=file_sha(path))


def prepare(archive,manifest_path,staged,destination,*,resume_plan_path=None):
    archive,manifest_path,staged,destination=map(lambda p:Path(p).resolve(),(archive,manifest_path,staged,destination))
    for p in (archive,manifest_path,staged,destination):p.relative_to(ROOT)
    if staged.exists() or destination.exists():raise FileExistsError('New suffix stage and packet required')
    if file_sha(archive)!=ORIGINAL_PACKET:raise ValueError('Exact original four-model packet required')
    unpack(archive,staged,32*1024**2)
    entries=['research.act_eval_suffix_20261024.'+name for name in MODULES]
    found,external=closure(ROOT,entries)
    for path in set(found.values()):
        relative=path.relative_to(ROOT);target=staged/relative
        if target.exists():
            if file_sha(target)!=file_sha(path):raise ValueError('Original staged dependency changed: '+str(relative))
        else:
            target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
    manifest=read(manifest_path)
    for row in manifest['evidence'].values():
        source=(ROOT/row['path']).resolve();source.relative_to(ROOT)
        target=(staged/row['path']).resolve();target.relative_to(staged)
        if source.stat().st_size!=row['bytes'] or file_sha(source)!=row['sha256']:
            raise ValueError('Original continuation evidence changed')
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():raise FileExistsError('Evidence target already exists')
        shutil.copyfile(source,target)
    target=staged/'inputs/CONTINUATION.json';shutil.copyfile(manifest_path,target)
    config=read(staged/'CONFIG.json');config['continuation']=reference(staged,target)
    resume=None
    if resume_plan_path is not None:
        from research.act_eval_resume_20261024.restore import validate_plan
        resume_plan_path=Path(resume_plan_path).resolve();resume_plan_path.relative_to(ROOT)
        resume=read(resume_plan_path);validate_plan(ROOT,resume)
        if resume['successor_manifest']!=manifest:raise ValueError('Exact successor restore manifest required')
        for row in resume['metadata']:
            source=ROOT/row['path'];target=staged/row['path'];target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():
                if file_sha(target)!=row['sha256']:raise ValueError('Conflicting predecessor evidence')
            else:shutil.copyfile(source,target)
        target=staged/'inputs/RESUME_PREFIX.json';shutil.copyfile(resume_plan_path,target)
        config['resume_prefix']=reference(staged,target)
        validate_plan(staged,resume)
    config['source_sha256']={p.relative_to(staged).as_posix():file_sha(p) for p in staged.rglob('*.py')}
    validate(staged,read(staged/config['contract']['path']),manifest);sources(staged,config)
    # These are new staging files; the original immutable packet stays untouched.
    import json
    def replace(name,value):(staged/name).write_text(json.dumps(value,indent=2)+'\n',encoding='utf8')
    replace('CONFIG.json',config)
    plan=read(staged/'BOOTSTRAP_PLAN.json');plan['config']=reference(staged,staged/'CONFIG.json');replace('BOOTSTRAP_PLAN.json',plan)
    assembled=read(staged/'ASSEMBLED.json');assembled.update(config_sha256=file_sha(staged/'CONFIG.json'),
        original_source_packet_sha256=ORIGINAL_PACKET,continuation_sha256=digest(manifest))
    replace('ASSEMBLED.json',assembled)
    result=seal(staged,destination)
    cold=destination/'cold';validate(cold,read(cold/config['contract']['path']),manifest);sources(cold,config)
    code='import sys,importlib;sys.path.insert(0,sys.argv[1]);[importlib.import_module(n) for n in '+repr(entries)+']'
    checked=subprocess.run([sys.executable,'-I','-B','-c',code,str(cold)],cwd=cold,capture_output=True,text=True)
    if checked.returncode:raise RuntimeError('Cold suffix imports failed: '+checked.stderr[-1500:])
    result.update(status='SUFFIX_PACKET_VERIFIED_HOST_ADMISSION_REQUIRED',continuation_sha256=digest(manifest),
        suffix_cold_imports=entries,historical_unknown=1,
        remaining_episodes=resume['expected_counts']['NOT_RUN'] if resume else 383,actual_native_calls=0)
    if resume is not None:
        validate_plan(cold,resume)
        result['resume_plan_sha256']=digest(resume)
    durable_new(destination/'SUFFIX_PREPARED.json',result)
    return result
