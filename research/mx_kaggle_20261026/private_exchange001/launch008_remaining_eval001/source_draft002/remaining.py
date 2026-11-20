"""Prospective eval-only transplant; original MX008 stays closed and immutable.

No provider implementation or allocation. Root supplies fully read-back capsules
and runs execute() inside its newly admitted, bounded original host lifecycle.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile

CONTRACT='f6060a1f5ef8c8e87cf36fa34712eb8b056b46e076af1040ef779dcab1cc17dd'
OLD_ENDPOINT='lotus30/mx-original500-24-launch008@0a3bd903377247abb1376a0ea8309f4e'
READBACK='9ae78dffc5ccfab07e463902ebf207462c6d79fe13c8b01652624315879b924a'
TERMINAL='bf7773d15265a61736f9acf142019b4e4541be1a1e7db4d3729b5ecf4718d40e'
PACKET='3eac9bbb59bc44f7888a632661d2fe35b2c13d947961e9438f4968a0aaa80fd9'
COMPLETED=['C0-2036308000-home','C0-2036308000-target_x_p030']
CAPSULES={'C0':('e27f6c6b7730eedde5462c655cfc2887635457d95c1f6eb55ad0beaf14d4d837',390569489),
          'C1':('cc844725e7208464227815b58fe61bdbf6aba8c62ed762e3dfa557e75b0d9302',390569489)}
CAPSULE_IDS={'C0':'1Tv0zpes5EGJGcpsBiIVw2Td7qovZFTeV','C1':'19unFTNA8E1eLa3gK0lDnUJjuAkwEzSTu'}

def read(path):return json.loads(Path(path).read_bytes())
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024**2),b''):h.update(chunk)
    return h.hexdigest()
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf8') as f:json.dump(value,f,indent=2);f.write('\n')
def require_hash(path,digest):
    if Path(path).is_symlink() or sha(path)!=digest:raise ValueError('Pinned input bytes differ: '+str(path))
def relative(name):
    p=PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts or '\\' in name or ':' in name or p.parts[0]!='run':
        raise ValueError('Unsafe source member')
    return Path(*p.parts[1:])

def remaining_budget(saved):
    if saved['pending'] is not None:raise ValueError('Pending native attempt cannot replay')
    result={}
    for k,cap in saved['caps'].items():
        used=saved['charged'][k]
        if type(cap)!=int or type(used)!=int or not 0<=used<=cap:raise ValueError('Invalid cumulative budget')
        result[k]=cap-used
    return result

def hydrate_capsules(api_factory,boundary,output):
    """Root's original verified GET interface; writes only two new local inputs."""
    output=Path(output);output.mkdir(parents=True,exist_ok=False);paths={}
    for arm,(digest,size) in CAPSULES.items():
        path=output/(arm+'.pt');boundary.ensure();boundary.inflight=True
        try:
            with path.open('xb') as sink:count=api_factory().verify_bytes(CAPSULE_IDS[arm],digest,size,sink)
        finally:boundary.inflight=False
        if count!=size or path.stat().st_size!=size:raise ValueError('Incomplete capsule GET')
        require_hash(path,digest);paths[arm.lower()]=str(path)
    return paths

def prepare(evidence,terminal,packet,c0,c1,output,endpoint):
    evidence=Path(evidence).resolve();output=Path(output).resolve()
    if output.exists() or output==evidence or evidence in output.parents:
        raise ValueError('A separate new output directory is required')
    if not endpoint or endpoint==OLD_ENDPOINT or '@' not in endpoint or endpoint.rsplit('@',1)[1]==OLD_ENDPOINT.rsplit('@',1)[1]:
        raise ValueError('Explicit fresh prospective endpoint and nonce required')
    require_hash(evidence/'PARTIAL_READBACK.json',READBACK);require_hash(terminal,TERMINAL);require_hash(packet,PACKET)
    ended=read(terminal)
    if ended['child_exit']['returncode']!=0 or ended['child_exit']['live_group_members'] or not ended['child_exit']['stdout_closed']:
        raise ValueError('Original child must be closed')
    receipt=read(evidence/'PARTIAL_READBACK.json');source=evidence/'evidence/run'
    if read(source/'IDENTITY.json')!=dict(endpoint=OLD_ENDPOINT,contract_sha256=CONTRACT):raise ValueError('Original identity differs')
    for name,ref in receipt['members'].items():
        p=source/relative(name);require_hash(p,ref['sha256'])
        if p.stat().st_size!=ref['bytes']:raise ValueError('Original member size differs')
    if sorted(p.stem.removesuffix('.RESULT') for p in (source/'evaluation').glob('*.RESULT.json'))!=COMPLETED:
        raise ValueError('Exact two completed evaluations required')
    if any((source/p).exists() for p in ['FAILURE.json','RESULT.json','evaluation/FINAL.json']):raise ValueError('Unexpected terminal science state')
    budget=read(source/'evaluation/native_ledger/NATIVE_BUDGET.json');remaining=remaining_budget(budget)
    with tarfile.open(packet) as archive:
        contract_raw=archive.extractfile('MX_CONTRACT.json').read()
        contract=json.loads(contract_raw)
        original_sources={n:hashlib.sha256(archive.extractfile(n).read()).hexdigest() for n in archive.getnames()
                          if n.startswith('research/') and n.endswith('.py')}
    if hashlib.sha256(contract_raw).hexdigest()!=CONTRACT:raise ValueError('Original contract changed')
    units=[f'{a}-{r}-{c}' for a in contract['arms'] for r in contract['development_roots'] for c in contract['conditions']]
    if units[:2]!=COMPLETED or len(units)!=24:raise ValueError('Original unit ordering changed')
    for arm,path in [('C0',c0),('C1',c1)]:
        digest,size=CAPSULES[arm];require_hash(path,digest)
        if Path(path).stat().st_size!=size:raise ValueError('Full final capsule required')
    # All validation precedes materialization. A partial failed output is retained,
    # never accepted by execute because its final STAGED.json will be absent.
    output.mkdir(parents=True,exist_ok=False)
    for name in receipt['members']:
        rel=relative(name);target=output/rel;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source/rel,target)
    changed=['IDENTITY.json']+[f'training/{a}/{n}.json' for a in ['C0','C1'] for n in ['FINAL','STATUS']]
    for name in changed:
        target=output/'origin008'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source/name,target)
    # Exclusive new files copied above may now be rebased; originals remain exact.
    (output/'IDENTITY.json').unlink();write(output/'IDENTITY.json',dict(endpoint=endpoint,contract_sha256=CONTRACT))
    for arm,path in [('C0',c0),('C1',c1)]:
        checkpoint=output/f'training/{arm}/step0250.pt';shutil.copyfile(path,checkpoint);require_hash(checkpoint,CAPSULES[arm][0])
        for name in ['FINAL','STATUS']:
            p=output/f'training/{arm}/{name}.json';value=read(p);value['checkpoint']=str(checkpoint);p.unlink();write(p,value)
    staged=dict(schema='mx008.remaining-eval.prospective001',endpoint=endpoint,contract_sha256=CONTRACT,
        predecessor_endpoint=OLD_ENDPOINT,predecessor_terminal_sha256=TERMINAL,partial_readback_sha256=READBACK,
        source_packet_sha256=PACKET,original_sources=original_sources,completed_units=COMPLETED,
        remaining_units=units[2:],prior_updates=500,new_updates=0,prior_episodes=2,new_episodes_max=22,
        inherited_eval_budget=budget,remaining_eval_budget=remaining,
        checkpoint_refs={a:read(source/f'training/{a}/FINAL.json')['provider'] for a in ['C0','C1']},
        archive_policy='ALL_NEW_RUN_SMALL_EVIDENCE_PLUS_PINNED_EXTERNAL_FINAL_CAPSULE_REFS_NO_DUPLICATE_TENSORS',
        whole_predecessor_archive_verified=False,
        initial_files={p.relative_to(output).as_posix():sha(p) for p in output.rglob('*') if p.is_file()})
    write(output/'STAGED.json',staged)
    return dict(run=str(output),stage_sha256=sha(output/'STAGED.json'),remaining_units=22,remaining_eval_budget=remaining)

@contextmanager
def no_new_training():
    from research.act_time_mix_20261021.formal_v1 import train,prefix
    previous=(train.run,prefix.run)
    def refused(*args,**kwargs):raise RuntimeError('No new training/prefix operations in remaining evaluation')
    train.run=prefix.run=refused
    try:yield
    finally:train.run,prefix.run=previous

def execute(config_path,config_sha,stage_sha,preparation=None):
    """Call within root's admitted finite supervisor + original mailbox binding.

    Deliberately one attempt: source transplant cannot be used to reset consumed
    budgets after a partial continuation. A later continuation needs new evidence.
    """
    require_hash(config_path,config_sha);cfg=read(config_path);run=Path(cfg['run_root'])
    require_hash(run/'STAGED.json',stage_sha);staged=read(run/'STAGED.json')
    if cfg.get('resume') is not True or cfg['endpoint']!=staged['endpoint'] or cfg['contract_sha256']!=CONTRACT:
        raise ValueError('Exact prospective resume configuration required')
    if (run/'STOP').exists() or (run/'CONTINUATION_OPENED.json').exists():raise ValueError('Stopped or already opened continuation')
    for name,digest in staged['initial_files'].items():require_hash(run/name,digest)
    from research.act_time_mix_20261021.formal_v1 import job
    # Check the implementation actually imported, not a different supplied tree.
    actual_root=Path(job.__file__).resolve().parents[3]
    for name,digest in staged['original_sources'].items():require_hash(actual_root/name,digest)
    require_hash(Path(cfg['package_root'])/cfg['contract_path'],CONTRACT)
    write(run/'CONTINUATION_OPENED.json',dict(endpoint=cfg['endpoint'],stage_sha256=stage_sha,new_updates=0,new_episodes_max=22))
    if preparation is None:raise ValueError('Original completed preparation binding required')
    from research.mx_kaggle_20261025 import scientific_entry
    with no_new_training():
        result=scientific_entry.execute(preparation,
            '4a7df23fb3e4cfcbd591a5e5fde445173984ff64fb501161c79c53a9fe82f719',config_path,config_sha)
    write(run/'CONTINUATION_RETURN.json',dict(result=result))
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    prep=sub.add_parser('prepare')
    for name in ['evidence','terminal','packet','c0','c1','output','endpoint']:prep.add_argument('--'+name,required=True)
    run=sub.add_parser('execute')
    for name in ['config','config-sha','stage-sha','preparation']:run.add_argument('--'+name,required=True)
    a=p.parse_args();value=vars(a);command=value.pop('command')
    print(json.dumps(prepare(**value) if command=='prepare' else execute(value['config'],value['config_sha'],value['stage_sha'],value['preparation']),indent=2))
if __name__=='__main__':main()
