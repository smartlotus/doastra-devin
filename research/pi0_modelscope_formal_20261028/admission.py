"""Read-only formal admission and finite session boundary; standard library."""
import hashlib
import json
import math
from pathlib import Path
import time
import sys
import os
import importlib.metadata

CONTRACT_SHA='822d0732d1b0a94cd4351cc9e8ec3119df6f1e9908ea5bfded6782d9997eb648'
LOCK_SHA='6f604e5bdd623bf7da0ede099b2e4ac7a96ae5defe142b89b6c728c2dd523f99'
MANIFEST='b20b551eadb3f385c5a3a00e83deec553a913a8ce64a2cd8b4f1fb2fb0ed4304'
STATS='0745c569c973e2bff5335c6a67f13658190d1ca90e5c008e6f65b59fc0183fad'


def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024**2),b''): h.update(block)
    return h.hexdigest()


def local(root,name):
    p=(Path(root)/name).resolve();p.relative_to(Path(root).resolve());return p


def check_receipt(root,name):
    p=Path(root)/(name+'.pt');r=read(p.with_suffix('.receipt.json'))
    if r['file']!=p.name or r['bytes']!=p.stat().st_size or r['sha256']!=sha(p):
        raise ValueError('Actual qualification checkpoint bytes differ')


def native_comparison(old,actual):
    problems=[]
    if actual['python']!=old['python']: problems.append('Exact sys.version mismatch')
    if actual['versions']!=old['versions']: problems.append('Native distribution versions mismatch')
    if actual['mujoco_library_sha256']!=old['mujoco_library_sha256']: problems.append('libmujoco bytes mismatch')
    if actual['platform']!='linux' or actual['MUJOCO_GL']!='osmesa' or actual['PYOPENGL_PLATFORM']!='osmesa':
        problems.append('Linux OSMesa environment mismatch')
    return dict(status='NATIVE_PRECOMPUTE_COMPATIBLE_NOT_QUALIFIED' if not problems else 'NATIVE_PRECOMPUTE_INCOMPATIBLE',
                reasons=problems,expected=old,actual=actual,native_calls=0,model_calls=0)


def native_precompute(root):
    root=Path(root);contract=read(root/'OBSERVATION_CONTRACT.json')
    if sha(root/'OBSERVATION_CONTRACT.json')!='275f56482c65c3f2f5d81a7d23ac8dcec11d185162c2750e2cca1830fc568b30':
        raise ValueError('Original observation contract required')
    metadata=root/'metadata/OLD_NATIVE_ENVIRONMENT.json'
    if sha(metadata)!=contract['production_assets']['metadata/OLD_NATIVE_ENVIRONMENT.json']:
        raise ValueError('Original native metadata bytes required, no rewritten ABI')
    old=read(metadata);versions={}
    for name in old['versions']:
        try: versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: versions[name]=None
    library=None
    try:
        path=importlib.metadata.distribution('mujoco').locate_file('mujoco/libmujoco.so.3.3.7')
        if path.is_file(): library=sha(path)
    except importlib.metadata.PackageNotFoundError: pass
    return native_comparison(old,dict(python=sys.version,versions=versions,mujoco_library_sha256=library,
        platform=sys.platform,MUJOCO_GL=os.environ.get('MUJOCO_GL'),PYOPENGL_PLATFORM=os.environ.get('PYOPENGL_PLATFORM')))


def check_qualification(qroot,project):
    qroot=Path(qroot);project=Path(project).resolve()
    result=read(qroot/'RESULT.json');qualified=read(qroot/'QUALIFIED.json');qb=read(qroot/'BINDING.json')
    if result['status']!='AMD_PI0_QUALIFICATION_PASS_NOT_FORMAL' or qualified['status']!='ACTUAL_HIP_PI0_QUALIFICATION_ONLY':
        raise ValueError('Actual AMD Pi0 qualification PASS required')
    if result['phases']!=[dict(phase=p,returncode=0,timeout=False) for p in ('reference','replay')]:
        raise ValueError('Both actual worker processes must have succeeded')
    if not 10<=qualified['lineage_updates']<=20 or qualified['lineage_updates']!=qb['updates'] or qualified['actual_optimizer_returns']!=qb['updates']+1:
        raise ValueError('Qualification counters differ')
    replay=read(qroot/'FRESH_PROCESS_REPLAY.json')
    if (replay['status'],replay['rtol'],replay['atol'])!=('PASS_THIS_HIP_STATE_ONLY',1e-5,1e-6):
        raise ValueError('Original replay tolerance PASS required')
    if read(qroot/'OPENED.json')['binding_sha256']!=sha(qroot/'BINDING.json'):
        raise ValueError('Qualification binding changed')
    for name,digest in qb['sources'].items():
        if sha(local(project,name))!=digest: raise ValueError('Qualified project source changed: '+name)
    for name,digest in qb['runner_sources'].items():
        if sha(local(project/'research/pi0_modelscope_runner_20261028',name))!=digest:
            raise ValueError('Qualification runner source changed')
    for name,digest in qb['files'].items():
        if sha(name)!=digest: raise ValueError('Qualified environment/asset changed')
    for name in ('step1','reference_step2','qualification_final'): check_receipt(qroot,name)
    return qb


def validate(root,b,contract):
    root=Path(root).resolve();project=Path(b['project']).resolve()
    if b['schema']!='pi0.modelscope.formal.binding.v1' or b['provider']!='modelscope' or not b['session_id']:
        raise ValueError('Explicit actual ModelScope session binding required')
    if b['scientific_contract_sha256']!=CONTRACT_SHA or sha(contract)!=CONTRACT_SHA:
        raise ValueError('Original science004 contract bytes required')
    if b['data_manifest_sha256']!=MANIFEST or b['stats_sha256']!=STATS:
        raise ValueError('Original common data/statistics required')
    if sha(root/'ENVIRONMENT_SOURCE_LOCK.json')!=LOCK_SHA or sha(project/'plans/pi0_min_train_20261021/ENVIRONMENT_SOURCE_LOCK.json')!=LOCK_SHA:
        raise ValueError('Original upstream lock required')
    required={'PUBLIC_STORAGE.json','NAMESPACE.json','drive_transport.py','BACKEND_BINDING.json',
              'OBSERVATION_CONTRACT.json','TOKENIZER_FILES.json','base/config.json','ASSET_REVISIONS.json'}
    if not required<=b['source_and_asset_sha256'].keys(): raise ValueError('Required source/asset bindings missing')
    for name,digest in b['source_and_asset_sha256'].items():
        if sha(local(root,name))!=digest: raise ValueError('Bound package changed: '+name)
    c=read(contract)
    if sha(root/'BACKEND_BINDING.json')!=c['native_backend']['source_binding']['sha256'] or sha(root/'OBSERVATION_CONTRACT.json')!=c['native_backend']['fixed_reference']['sha256']:
        raise ValueError('Exact original native contracts required')
    if read(root/'NAMESPACE.json')['line']!='pi0': raise ValueError('Real pi0 storage namespace required')
    # Provider identity is root's authenticated observation; never fabricate it.
    receipt=b['provider_observation']
    if not receipt['path'] or sha(receipt['path'])!=receipt['sha256']:
        raise ValueError('Actual provider observation bytes missing')
    if receipt['session_id']!=b['session_id'] or receipt['provider']!='modelscope':
        raise ValueError('Provider observation session differs')
    qb=check_qualification(b['qualification_run'],project)
    if (qb['base_sha256'],qb['data_manifest_sha256'],qb['stats_sha256'])!=(c['model']['base_sha256'],MANIFEST,STATS):
        raise ValueError('Qualified scientific identities differ')
    for name in ('base/config.json','TOKENIZER_FILES.json','ASSET_REVISIONS.json','ENVIRONMENT_SOURCE_LOCK.json'):
        if sha(root/name)!=sha(Path(qb['assets'])/name): raise ValueError('Formal assets differ from qualification')
    ref=b['amd_native_binding']
    if sha(ref['path'])!=ref['sha256']: raise ValueError('AMD native binding bytes differ')
    amd=read(ref['path'])
    if amd['schema']!='pi0.amd.native.python.binding.v1' or Path(amd['preflight']).resolve()!=Path(qb['environment']).resolve():
        raise ValueError('Native migration must bind the same qualified HIP preflight')
    native_dir=project/'research/pi0_modelscope_native_20261028'
    if set(b['native_adapter_sources'])!={p.name for p in native_dir.glob('*.py')} or not b['native_adapter_sources']:
        raise ValueError('Complete new native adapter sources required')
    for name,digest in b['native_adapter_sources'].items():
        if sha(local(native_dir,name))!=digest: raise ValueError('Native adapter source changed')
    for name,digest in b['adapter_sources'].items():
        if sha(local(Path(__file__).parent,name))!=digest: raise ValueError('Formal adapter source changed')
    if set(b['adapter_sources'])!={p.name for p in Path(__file__).parent.glob('*.py')}:
        raise ValueError('Full formal adapter source inventory required')
    boundary=Boundary(root,b);boundary.before_phase()
    if sys.platform!='linux': raise RuntimeError('Linux before actual HIP environment admission')
    from research.pi0_modelscope_native_20261028.gate import precompute
    native=precompute(root,read(root/'OBSERVATION_CONTRACT.json'),amd)
    if native['status']!='AMD_NATIVE_ENVIRONMENT_BOUND_NOT_REPLAYED':
        raise ValueError('Versioned AMD native environment not admitted')
    return boundary,qb


class Boundary:
    def __init__(self,root,b):
        self.root,self.binding=Path(root),b
        start,end=b['session_start_epoch'],b['deadline_epoch']
        reserve=b['closeout_reserve_seconds']
        if not all(isinstance(x,(int,float)) and math.isfinite(x) for x in (start,end,reserve)) or start>time.time() or end<=start or reserve<1200 or end-start<=reserve:
            raise ValueError('Finite original session clock and >=1200s reserve required')
        # Formal budget is explicitly supplied, never inferred from100h UI.
    def deadline(self):
        expiry=read(self.root/'.private/access.json')['expires_at_epoch']
        return min(self.binding['deadline_epoch'],expiry)-self.binding['closeout_reserve_seconds']
    def reason(self):
        if (self.root/'STOP').exists(): return 'SCOPED_STOP'
        if time.time()>=self.deadline()-120: return 'SESSION_OR_CREDENTIAL_SAVE_BOUNDARY'
        return None
    def before_phase(self):
        reason=self.reason()
        if reason: raise RuntimeError(reason)
    def stop_requested(self): return self.reason() is not None
    def follow_credentials(self,ledger):
        # Callback composition is the original supported ledger hook, not a gate bypass.
        def tick():
            self.before_phase();ledger.deadline=self.deadline()
        ledger.tick=tick
