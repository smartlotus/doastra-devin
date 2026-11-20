"""Thin adapter around B1's existing T1 exchange and original Store."""
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

from .persistence import Checkpoints
from research.pusht_formal_act_20261024.portable_unit.access_boundary import ScopedStop


def read(path):return json.loads(Path(path).read_bytes())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ExchangeStopped(ScopedStop):
    clean_resume=False


def restore_exchange(controlled):
    """A new child must retain the exact confirmed T1 sequence, never reset it."""
    base=Path(controlled.base);path=base/'QUEUE_STATE.json'
    claims=list((base/'private').glob('T1_CLAIM_*.json'))
    if not path.exists():
        if claims or list((base/'private').glob('T1_TERMINAL_*.json')):
            raise ValueError('T1 evidence exists without original queue state')
        return
    state=read(path);events=state.get('credential_events',{})
    if (state.get('opened_root') is not None or state.get('scientific_write_inflight')
            or state.get('credential_request') is not None
            or type(state.get('credential_renewals')) is not int
            or state['credential_renewals']!=len(events)):
        raise ValueError('Original T1 exchange is not closed')
    ids={p.name[len('T1_CLAIM_'):-5] for p in claims}
    terminal_ids={p.name[len('T1_TERMINAL_'):-5] for p in (base/'private').glob('T1_TERMINAL_*.json')}
    if ids!=set(events) or terminal_ids!=set(events):
        raise ValueError('Unresolved or unrecorded original T1 event')
    for rid,event in events.items():
        if (event.get('request_id')!=rid or event.get('status')!='ACTIVE_CONFIRMED'
                or event.get('endpoint')!=controlled.identity['endpoint']
                or read(base/'private'/('T1_TERMINAL_'+rid+'.json'))!=event):
            raise ValueError('Original confirmed T1 event differs')
    sequence=['data_renew_'+str(i).zfill(3) for i in range(1,len(events)+1)]
    if set(sequence)!=set(events):raise ValueError('Original B1 renewal sequence differs')
    if sequence and events[sequence[-1]]['candidate_sha256']!=sha(base/'private/access.json'):
        raise ValueError('Active slot differs from latest confirmed T1 event')
    controlled.state=state


class Boundary:
    def __init__(self,controlled,operation_seconds):
        if type(operation_seconds) not in (int,float) or not math.isfinite(operation_seconds) or operation_seconds<=0:
            raise ValueError('Measured finite complete-operation bound required')
        self.controlled=controlled;self.base=Path(controlled.base)
        self.operation_seconds=operation_seconds;self.inflight=False;self.closeout_only=False
        self.pending_output=False
        controlled.pending_output=lambda:self.pending_output
        restore_exchange(controlled)

    def ensure(self):
        if self.inflight:raise ValueError('No exchange inside a compute/provider operation')
        if not self.closeout_only and (self.base/'STOP').exists():raise ScopedStop('B1 STOP at closed boundary')
        if self.pending_output and not self.closeout_only:
            raise RuntimeError('Original uncertain B1 output must be reconciled')
        try:
            self.controlled.require(self.operation_seconds,closeout=self.closeout_only)
        except Exception:
            if not self.closeout_only and (self.base/'STOP').exists():
                if self.controlled.state.get('credential_request') is not None:
                    raise ExchangeStopped('B1 original T1 event unresolved; preserve capsule without clean resume') from None
                raise ScopedStop('B1 STOP during original T1 exchange') from None
            raise


class BoundCheckpoints(Checkpoints):
    def publish(self,*args):
        if self.boundary.pending_output:raise RuntimeError('Unresolved original B1 publication')
        self.boundary.pending_output=True
        result=super().publish(*args)
        self.boundary.pending_output=False
        return result

    def reconcile(self,*args):
        result=super().reconcile(*args)
        self.boundary.pending_output=False
        return result


def verify_integration_sources(root,outer):
    """Bind the additional runtime closure into the same qualification basis."""
    names=['research.b1_formal30_20261024.'+v for v in ('runtime','persistence')]
    names+=['research.pusht_formal_act_20261024.portable_unit.'+v for v in
            ('provider_persistence','checkpoint_store','access_boundary','manifest')]
    names+=['research.pusht_formal_eval_20261024.'+v for v in ('ledger','models','design')]
    names+=['research.pusht_act_pool_20261021.portable_unit.manifest']
    names+=['research.b1_remaining_20261024.completed_prefix']
    index={a['relative_path']:a['sha256'] for a in outer['assets']}
    declared=outer['runtime']['b1_integration_source_sha256']
    modules={}
    for name in names:
        module=importlib.import_module(name);modules[name]=module
        for n in range(1,len(name.split('.'))):
            parent='.'.join(name.split('.')[:n]);modules[parent]=sys.modules[parent]
    for name,module in modules.items():
        if not getattr(module,'__file__',None):continue
        rel=name.replace('.','/')+('/__init__.py' if hasattr(module,'__path__') else '.py')
        if declared.get(rel)!=sha(module.__file__) or index.get(rel)!=declared[rel] or sha(Path(root)/rel)!=declared[rel]:
            raise ValueError('Actual B1 integration source closure differs: '+rel)


def create(root,outer,*,closeout=False):
    """Called only after the prospective manifest has verified all staged assets."""
    return connect(root,outer['runtime']['b1_provider'],closeout=closeout)


def bootstrap(root,index_path,expected_index_sha256,*,closeout=False):
    """Original T1 for cold input GETs before a data deployment can exist.

    This does not construct a manifest or qualify a training deployment.
    The host binding supplies the source-index digest, not the downloaded index.
    """
    root=Path(root).resolve();index_path=Path(index_path).resolve()
    if sha(index_path)!=expected_index_sha256:raise ValueError('Host-bound source index differs')
    index=read(index_path)
    if index.get('status')!='SOURCE_ONLY_NOT_ADMITTED':raise ValueError('Expected source-only cold package')
    for relative,row in index['sources'].items():
        path=(root/relative).resolve();path.relative_to(root)
        if path.stat().st_size!=row['size_bytes'] or sha(path)!=row['sha256']:
            raise ValueError('Cold source member differs')
    verify_integration_sources(root,dict(assets=[dict(relative_path=k,sha256=v['sha256'])
        for k,v in index['sources'].items()],runtime=dict(b1_integration_source_sha256=index['b1_integration_source_sha256'])))
    binding=dict(task_id='B1-NEXT-PAIRED120-20261024',owner_thread='01a1697a-601b-7c50-bc59-0cda4d940adf',
        module_directory='b1_t1',source_sha256=index['t1_source_sha256'],namespace_path='b1_t1/NAMESPACE.json',
        namespace_sha256=index['sources']['b1_t1/NAMESPACE.json']['sha256'],complete_operation_seconds=300)
    _,boundary=connect(root,binding,closeout=closeout)
    return boundary.controlled.objects,boundary


class CloseoutNamespaceLease:
    """Allow only the constructor's namespace read under the real closeout reserve."""
    def __init__(self,raw):self.raw=raw
    def require(self,seconds,closeout=False):return self.raw.require(seconds,closeout=True)


def connect(root,binding,*,closeout=False):
    """Share the original access slot and confirmed T1 history across phases."""
    root=Path(root).resolve()
    directory=(root/binding['module_directory']).resolve();directory.relative_to(root)
    required=('protocol','boundary','boundary_adapter','credential_lifetime','data_lifetime','io_common','drive_transport')
    sources=binding['source_sha256']
    if not {name+'.py' for name in required}<=set(sources):raise ValueError('Complete original T1 source binding required')
    for name,digest in sources.items():
        if Path(name).name!=name or sha(directory/name)!=digest:raise ValueError('Original T1 source drift')
    for name in required:
        if name in sys.modules and Path(sys.modules[name].__file__).resolve()!=directory/(name+'.py'):
            raise ValueError('Foreign standalone T1 module already loaded')
    sys.path.insert(0,str(directory))
    try:modules={name:importlib.import_module(name) for name in required}
    finally:sys.path.remove(str(directory))
    base=Path(os.environ['B1_EXCHANGE_BASE']).resolve()
    config=read(base/'JOB_CONFIG.json')
    if config['task_id']!=binding['task_id'] or config['owner_thread']!=binding['owner_thread']:
        raise ValueError('Actual B1 execution owner/task differs')
    namespace=(root/binding['namespace_path']).resolve();namespace.relative_to(root)
    raw=modules['credential_lifetime'].CredentialLifetime(base/'private/access.json',base/'STOP',
                                                        config.get('provider_lease_deadline_epoch'))
    # Reject unresolved historical exchange before even the namespace provider GET.
    controlled=modules['data_lifetime'].DataLifetime(base,raw,SimpleNamespace(pending=False),config['endpoint'])
    controlled.identity['owner']=binding['owner_thread']
    boundary=Boundary(controlled,binding['complete_operation_seconds'])
    objects=modules['io_common'].Objects(modules['drive_transport'],base/'private/access.json',namespace,
                                        binding['namespace_sha256'],base/'storage',CloseoutNamespaceLease(raw) if closeout else raw)
    objects.lease=raw  # Subsequent operations must explicitly request closeout themselves.
    controlled.objects=objects
    def factory(identity,actual_boundary):
        if actual_boundary is not boundary:raise ValueError('Foreign B1 boundary')
        return BoundCheckpoints(objects.store,read(namespace),boundary,identity)
    return factory,boundary


def prepare_child(boundary):
    """Observe a child's confirmed exchange, then reserve access for its successor."""
    restore_exchange(boundary.controlled)
    boundary.ensure()
