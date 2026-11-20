"""One allocated Kaggle boot: exact interpreter, original transport, unchanged relay."""
import hashlib,json,os,shutil,subprocess,sys,tarfile,time
from pathlib import Path,PurePosixPath

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()

def mount(ref):return Path('/kaggle/input/datasets')/ref.rsplit('/',1)[0]

def checked(path,row):
    if path.stat().st_size!=row['bytes'] or sha(path)!=row['sha256']:raise ValueError('Input bytes differ')

def unpack(source,target):
    target.mkdir(mode=0o700)
    with tarfile.open(source) as tar:
        for member in tar:
            name=PurePosixPath(member.name)
            if name.is_absolute() or '..' in name.parts or not member.isfile():raise ValueError('Regular relative packet member required')
            p=target.joinpath(*name.parts);p.parent.mkdir(parents=True,exist_ok=True)
            with tar.extractfile(member) as src,p.open('xb') as dst:shutil.copyfileobj(src,dst)

def child(payload):
    home=Path(payload['home']);base=Path(payload['config']['worker_base']);inp=mount(payload['input_ref'])
    runtime=home/'runtime';runtime.mkdir();env=dict(os.environ)
    for key in list(env):
        if key.startswith('PYTHON') or key in ('LD_PRELOAD','LD_LIBRARY_PATH'):env.pop(key)
    env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',PIP_NO_INDEX='1',PIP_DISABLE_PIP_VERSION_CHECK='1')
    log=(home/'setup.private.log').open('xb')
    def run(args,e=None):subprocess.run(list(map(str,args)),env=e or env,check=True,stdout=log,stderr=subprocess.STDOUT,timeout=120)
    assets=mount(payload['runtime_ref'])
    for name,row in payload['runtime_files'].items():
        p=assets/name;checked(p,row)
        if name.endswith('.deb'):run(['dpkg-deb','--extract',p,runtime])
    hook=runtime/'usr/lib/python3.13/sitecustomize.py';original=runtime/'etc/python3.13/sitecustomize.py'
    if not hook.is_symlink() or str(hook.readlink())!='/etc/python3.13/sitecustomize.py' or original.read_bytes()!=b'':raise ValueError('Original runtime hook differs')
    hook.unlink();hook.symlink_to('../../../etc/python3.13/sitecustomize.py')
    exact=runtime/'usr/bin/python3.13'
    if sha(exact)!=payload['binary_sha256']:raise ValueError('Exact interpreter binary differs')
    env['LD_LIBRARY_PATH']=str(runtime/'usr/lib/x86_64-linux-gnu')
    base_env=dict(env,PYTHONHOME=str(runtime/'usr'))
    venv=home/'venv';run([exact,'-I','-m','venv','--without-pip',venv],base_env)
    python=venv/'bin/python';run([python,'-I','-m','ensurepip','--default-pip'])
    training=mount(payload['training_ref'])
    if sha(training/'manifest.json')!=payload['training_manifest_sha256']:raise ValueError('Training manifest differs')
    lock=home/'requests.lock';lines=[]
    for row in payload['requests_wheels']:
        path=training/'wheels'/row['filename'];checked(path,row)
        lines.append(str(path)+' --hash=sha256:'+row['sha256'])
    lock.write_text('\n'.join(lines)+'\n')
    run([python,'-m','pip','install','--no-index','--no-deps','--require-hashes','-r',lock])
    run([python,'-B','-c','import sys,requests;assert sys.version=='+repr(payload['exact_python'])])
    cfg=payload['config'];grant=mount(payload['grant_ref'])/'access.json';checked(grant,payload['grant'])
    value=json.loads(grant.read_bytes())
    if set(value)!={'access_token','expires_at_epoch','scopes'} or value['expires_at_epoch']<=time.time()+1200:raise ValueError('Fresh short-only grant required before restore')
    (base/'private').mkdir(mode=0o700);shutil.copyfile(grant,base/'private/access.json')
    env.update(PYTHONPATH=str(home/'overlay')+':'+str(base),PYTHONSAFEPATH='1',HF_HUB_OFFLINE='1',
        OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    config=home/'WORKER_CONFIG.json';config.write_text(json.dumps(cfg))
    log.close()
    os.execve(str(python),[str(python),'-B','-m','research.act_eval_suffix_kaggle_20261026.prospective_mainline001.runtime','worker','--config',str(config)],env)

def entry(payload,started):
    os.umask(0o077);home=Path(payload['home']);home.mkdir(mode=0o700,exist_ok=False)
    base=Path(payload['config']['worker_base']);inp=mount(payload['input_ref'])
    archive=inp/'SOURCE_PACKET.tar.bin';checked(archive,payload['source_packet']);unpack(archive,base)
    overlay=home/'overlay';overlay.mkdir()
    for name,row in payload['overlay'].items():
        p=overlay/name;p.parent.mkdir(parents=True,exist_ok=True);raw=row['body'].encode()
        if hashlib.sha256(raw).hexdigest()!=row['sha256']:raise ValueError('Overlay changed')
        p.write_bytes(raw)
    (base/'JOB_CONFIG.json').write_text(json.dumps(payload['config']['context']))
    (base/'PROSPECTIVE_SCOPE.json').write_text(payload['scope_raw'])
    (base/'PROVIDER_CAP_EVIDENCE.json').write_text(payload['cap_raw'])
    path=home/'PAYLOAD.private.json';path.write_text(json.dumps(payload))
    source=home/'bootstrap.py';source.write_bytes((inp/'bootstrap.py').read_bytes())
    if sha(source)!=payload['bootstrap_sha256']:raise ValueError('Bootstrap changed')
    sys.path.insert(0,str(overlay))
    from research.act_eval_suffix_kaggle_20261026.prospective_mainline001.owned import supervise
    remaining=14390-(time.monotonic()-started)
    if remaining<=300:raise TimeoutError('Bootstrap total budget already exhausted')
    result={'status':'UNKNOWN_NOT_RELEASE_PROOF','scientific_counts':'UNKNOWN_WITHOUT_ORIGINAL_RECEIPTS'}
    try:
        with (home/'worker.private.log').open('xb') as log:
            supervise([sys.executable,'-B',str(source),'--child',str(path)],base/'STOP',remaining,stdout=log,stderr=subprocess.STDOUT)
        result['status']='ORIGINAL_WORKER_RETURNED_VERIFY_ORIGINAL_RECEIPTS'
    finally:
        # Only explicit small noncredential outputs. Never copy private directories/logs.
        out=Path('/kaggle/working/act_mainline002');out.mkdir(exist_ok=True)
        for name in ('FINAL.json','JOB_EXIT.json','WORKER_EXIT.json','OUTER_EXIT.json','DEPLOYMENT_BINDING.json'):
            p=base/name
            if p.is_file() and p.stat().st_size<1048576:shutil.copyfile(p,out/name)
        (out/'RESULT.json').write_text(json.dumps(result))

if __name__=='__main__':child(json.loads(Path(sys.argv[2]).read_bytes()))
