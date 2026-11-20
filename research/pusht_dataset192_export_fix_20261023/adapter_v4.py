"""DATA192 entry-scoped DIRECT route over the unchanged CPU export host."""
from pathlib import Path
import sys,time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
SHARED=ROOT/'scripts/colab_maintenance_20261021/execution/b1_windows_v2'
sys.path.insert(0,str(SHARED));sys.path.insert(0,str(ROOT))
from binding import read,write,sha,load_module
if 'research.pusht_dataset192_cloud_20261022.host' in sys.modules:
    raise RuntimeError('Use the independent DIRECT entry in a fresh process; no live module replacement')
transport=load_module(HERE/'transport_put_v4.py','data192_process_transport_v3')
sys.modules['transport']=transport
from research.pusht_dataset192_cloud_20261022 import host as original
ConfirmingContents=load_module(HERE/'upload_confirmation_v4.py','data192_upload_confirmation_v3').ConfirmingContents
TASK=original.TASK;OWNER=original.OWNER
REVISION='DATA192_GZIP32K_GET_CONFIRM_V4'

def validate(path,ticket_path=None,root=ROOT,require_access=True):
    b,inputs,contract=original.validate(path,ticket_path,root,require_access)
    if b.get('host_revision')!=REVISION or b.get('route_policy')!=transport.ROUTE_POLICY:
        raise ValueError('Exact prospective DATA192 DIRECT binding required')
    predecessor=b.get('host_predecessor',{})
    final=Path(root)/predecessor['final_path']
    if sha(final)!=predecessor['final_sha256'] or read(final).get('release',{}).get('status')!='RELEASE_CONFIRMED':
        raise ValueError('Closed failed predecessor proof differs')
    for name in ('adapter_v4.py','transport_put_v4.py','upload_confirmation_v4.py'):
        p=HERE/name
        if b['source_sha256'].get(p.relative_to(ROOT).as_posix())!=sha(p):
            raise ValueError('DIRECT entry source not bound: '+name)
    return b,inputs,contract

class Live(original.ReadbackLiveV6):
    def setup(self,private,**kwargs):
        super().setup(private,**kwargs)
        write(Path(private)/('PROCESS_ROUTE_'+str(time.time_ns())+'.json'),dict(policy=transport.ROUTE_POLICY,
            selected=transport.route_label(),automatic_route_fallback=False,process_only=True,TLS_verify=True))
    def contents(self,session):
        binding=read(Path(self.binding['run_dir'])/'BINDING.json')
        if session.endpoint!=binding['endpoint']:raise ValueError('Exact owned upload endpoint required')
        base='/content/data192_'+binding['notebook_uuid'].replace('-','')
        return ConfirmingContents(super().contents(session),base=base,endpoint=binding['endpoint'],notebook_uuid=binding['notebook_uuid'],
            private=Path(self.binding['private_dir'])/'bootstrap_uploads_v3')

class Plan(original.Plan):
    validate=staticmethod(validate)
    live_factory=Live

