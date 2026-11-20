"""Thin ACT002 and MX-R4 case mappings on the same Windows host lifecycle."""
import io
import json
from pathlib import Path
import time
from binding import ROOT,POLICY,read,sha,write,load_module
from host_runner import acquire
from consumer import Live,guard_identity,private_error

PROFILES={
 'act_time':dict(owner='01a15f00-677a-7382-b9ae-2cfbdee04592',scope='ACT-WIN-CASE002-HOST',
    case='plans/act_time_20261021/EXECUTION_CASE_002.json',case_sha='72cbcee5e250a64e330393e4f7fea09fb08aed6a7821762b9ff9c977e3bece5e',
    ticket='ACT_WINDOWS_CASE_ADMITTED',success='FINITE_SERVING_LOOP_PASS'),
 'mx01':dict(owner='01a15f00-70bc-78e2-a595-8e064a81be57',scope='MX-WIN-R4-HOST',
    case='plans/act_time_mix_20261021/EXECUTION_CASE_001.json',case_sha='d24992a270cd2676cab9a64d3037553a923b05891435791ab7ff49f26d145319',
    index='plans/act_time_mix_20261021/WINDOWS_CONSUMER_INPUTS_001.json',index_sha='a973fb12caa5cac9faf0a2a96a850398ca03c2dd63ed72b6f884022062eab2e5',
    ticket='MX_WINDOWS_CASE_ADMITTED',success='MX_MINIMAL_TRAINING_LOOP_PASS')}
CLOUD='scripts/colab_maintenance_20261021/execution/cloud_case.py'
CLOUD_SHA='e946ca7d34357a6cf71e37d14cd7388f51977f180225d354ddf7d2b184cf4d85'
CORE='scripts/colab_maintenance_20261021/execution/case_binding.py'
CORE_SHA='fd4614e8110a10dada5b73624ad8051e91ae5f0dbef24bb091e942e480a68cdb'


def validate(path,ticket_path=None,root=ROOT,require_access=True):
    root=Path(root);b=read(path);kind=b.get('case_kind');profile=PROFILES.get(kind)
    if b.get('ownership_revision')!='REJECT_PREEXISTING_ENDPOINT_V2':raise ValueError('Explicit ownership v2 finite host required')
    if not profile or b.get('schema')!='doastra.finite.windows.host_binding.v1':raise ValueError('Only ACT002 or MX-R4 finite Windows mappings accepted')
    if (b.get('owner_thread')!=profile['owner'] or b.get('scope')!=profile['scope'] or b.get('case_path')!=profile['case']
            or b.get('case_sha256')!=profile['case_sha'] or sha(root/profile['case'])!=profile['case_sha']
            or b.get('policy_mode')!=POLICY or b.get('user_time_cap')!='NO_USER_CAP' or b.get('user_CU_cap')!='NO_USER_CAP'):
        raise ValueError('Exact finite case owner/contract/policy required')
    if b.get('accelerator')!='T4' or b.get('sdk_request',{'variant':'GPU','accelerator':'T4','shape':0})!={'variant':'GPU','accelerator':'T4','shape':0}:
        raise ValueError('Original finite T4 hardware required')
    case=read(root/profile['case']);contract_path=root/case['contract_path']
    if sha(contract_path)!=case['contract_sha256'] or b['scientific_task_id']!=case['task_id']:raise ValueError('Original scientific contract/task differs')
    if 'index' in profile and sha(root/profile['index'])!=profile['index_sha']:raise ValueError('Original Windows input index differs')
    if sha(root/CLOUD)!=CLOUD_SHA or sha(root/CORE)!=CORE_SHA:raise ValueError('Original finite cloud adapter changed')
    for name,frozen in [('package',case['package']),('environment',case['environment'])]+[
            (k,v) for k,v in case['external_assets'].items() if isinstance(v,dict) and 'path' in v]:
        ref=b['references'][name]
        if not ref.get('file_id') or any(ref[k]!=frozen[k] for k in ('bytes','sha256')):raise ValueError('Fixed provider bytes differ: '+name)
    for name,digest in b['source_sha256'].items():
        source=(root/name).resolve();source.relative_to(root.resolve())
        if sha(source)!=digest:raise ValueError('Host source differs: '+name)
    for key in ('run_dir','private_dir','sdk_credential_path','access_path'):
        Path(b[key]).resolve().relative_to(root.resolve())
    if b.get('qualification_only') is False and (Path(b['canonical_project_root']).resolve()!=root or not (root/'.git').exists()):
        raise ValueError('Canonical project/shared allocation lock root required')
    if read(root/b['namespace_path'])['line']!=kind:raise ValueError('Wrong immutable namespace')
    if require_access:
        access=read(b['access_path'])
        if set(access)!={'access_token','expires_at_epoch','scopes'} or access['expires_at_epoch']<=time.time()+300:
            raise ValueError('Actual S access-only safety unavailable')
    if ticket_path is not None:
        expected=dict(status=profile['ticket'],scope=profile['scope'],owner_thread=profile['owner'],
            host_binding_sha256=sha(path),case_sha256=profile['case_sha'],contract_sha256=case['contract_sha256'],
            resource_policy_mode=POLICY,user_time_cap='NO_USER_CAP',user_CU_cap='NO_USER_CAP',hardware='GPU',accelerator='T4')
        if any(read(ticket_path).get(k)!=v for k,v in expected.items()):raise ValueError('Fresh exact finite-owner ticket required, not B1/old ticket')
    return b,case,read(contract_path)


def valid_closed(final,ended,b,case,owned):
    expected=dict(notebook_uuid=owned['notebook_uuid'],endpoint=owned['endpoint'],owner_thread=b['owner_thread'],
        case_id=case['case_id'],case_sha256=b['case_sha256'])
    if any(final.get(k)!=v for k,v in expected.items()):raise ValueError('Closed finite result belongs to another original scope')
    if (ended!=final['child_exit'] or ended.get('stdout_closed') is not True or type(ended.get('exit_code')) is not int
            or ended['child']['boot_id']!=final['remote_boot_id'] or type(ended['child'].get('start_ticks')) is not int):
        raise ValueError('Actual closed remote process/boot receipt missing')


def provider_final(api,b,case,owned):
    namespace=read(ROOT/b['namespace_path'])['parent_id'];generation='win-'+owned['notebook_uuid'][:8]+'-host-final'
    response=api.request('GET','https://www.googleapis.com/drive/v3/files',params={
        'q':"'"+namespace+"' in parents and trashed=false and name contains '"+generation+"-'",
        'fields':'files(id,name,size,appProperties,parents),nextPageToken','pageSize':10})
    try:value=response.json()
    finally:response.close()
    items=[m for m in value.get('files',[]) if m.get('name','').startswith(generation+'-') and m.get('appProperties',{}).get('doastra_line')==b['case_kind']]
    if value.get('nextPageToken') or len(items)>1:raise ValueError('Ambiguous finite delivery; no preferred result')
    if not items:return None
    meta=items[0];size=int(meta['size']);digest=meta['appProperties']['sha256']
    if not 0<size<=128*1024 or not meta['name'].endswith('-'+digest):raise ValueError('Tiny delivery size/identity differs')
    stream=io.BytesIO();api.verify_bytes(meta['id'],digest,size,stream)
    return json.loads(stream.getvalue())


def execute(b,case,contract,guard,observation,run,private,provider,capture,adapters,binding_path,ticket_path):
    owned=acquire(b,guard,run,provider,capture,adapters,binding_path,ticket_path,validate)
    session=adapters.store.get(b['alias']);notebook=owned['notebook_uuid'];base=b['remote_prefix']+'_'+notebook.replace('-','')
    if session is None or session.endpoint!=owned['endpoint']:raise ValueError('Original alias/endpoint differs')
    client=adapters.contents(session);runtime=adapters.runtime(session)
    write(run/'REMOTE_BINDING.json',dict(base=base,endpoint=owned['endpoint'],notebook_uuid=notebook,case_id=case['case_id']))
    def call(code,label):
        outputs=runtime.execute_code(code,timeout=60);write(private/(label+'_OUTPUTS.json'),dict(outputs=outputs))
        if any(x.get('output_type')=='error' for x in outputs):raise RuntimeError(label+' remote error; private outputs retained')
    try:
        write(run/'INIT_DISPATCH_INTENT.json',dict(base=base,endpoint=owned['endpoint'],epoch=time.time()))
        call('from pathlib import Path\nb=Path('+repr(base)+');assert not b.exists();b.mkdir();(b/"private").mkdir(mode=0o700)\n','REMOTE_CREATE')
        uploads={
            'cloud_case.py':ROOT/CLOUD,'case_binding.py':ROOT/CORE,'finite_launcher.py':Path(__file__).with_name('finite_launcher.py'),
            'CASE.json':ROOT/b['case_path'],'CONTRACT.json':ROOT/case['contract_path'],
            'NAMESPACE.json':ROOT/b['namespace_path'],'drive_transport.py':ROOT/b['remote_transport_path']}
        for name,source in uploads.items():
            client.upload(str(source),base+'/'+name);target=private/('READBACK_'+name)
            client.download(base+'/'+name,str(target))
            if sha(target)!=sha(source):raise ValueError('Exact finite bootstrap transfer differs: '+name)
        client.upload(b['access_path'],base+'/private/access.json');target=private/'ACCESS_READBACK.json'
        client.download(base+'/private/access.json',str(target))
        if sha(target)!=sha(b['access_path']):raise ValueError('Private actual access transfer differs')
        cfg=dict(work=base+'/work',case_path=base+'/CASE.json',case_sha256=b['case_sha256'],contract_path=base+'/CONTRACT.json',
            contract_sha256=case['contract_sha256'],owner_thread=b['owner_thread'],namespace=base+'/NAMESPACE.json',
            transport_path=base+'/drive_transport.py',transport_sha256=sha(ROOT/b['remote_transport_path']),
            access_path=base+'/private/access.json',references=b['references'],endpoint=owned['endpoint'],notebook_uuid=notebook)
        write(private/'CLOUD_CONFIG.json',cfg);client.upload(str(private/'CLOUD_CONFIG.json'),base+'/CLOUD_CONFIG.json')
        code=('import subprocess,sys\nfrom pathlib import Path\nb=Path('+repr(base)+')\n'
            'log=(b/"launcher_stdout.log").open("xb")\np=subprocess.Popen([sys.executable,"-B",str(b/"finite_launcher.py"),"--base",str(b)],'
            'cwd=b,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)\nprint(p.pid)\n')
        write(run/'COMPUTE_DISPATCH_INTENT.json',dict(endpoint=owned['endpoint'],notebook_uuid=notebook,case_id=case['case_id'],epoch=time.time()))
        try:call(code,'COMPUTE_DISPATCH')
        except Exception as exc:write(run/'DISPATCH_OUTCOME_UNKNOWN.json',dict(error_type=type(exc).__name__,reexec=False,epoch=time.time()))
        number=0
        while True:
            if (run/'STOP').exists() or (run/'guard/GUARD_STOP_REQUEST.json').exists():raise RuntimeError('Original owner STOP/guard request')
            if time.time()+300>=read(b['access_path'])['expires_at_epoch']:raise RuntimeError('Actual access expiry; preserve partial UNKNOWN')
            number+=1;seen={};errors=[]
            for name in ('HOST_FINAL.json','HOST_JOB_EXIT.json','HOST_OWNER.json','work/STATE.json'):
                try:
                    target=private/('OBS_'+str(number)+'_'+name.replace('/','_'));client.download(base+'/'+name,str(target));seen[name]=read(target)
                except Exception as exc:errors.append(dict(name=name,error_type=type(exc).__name__))
            final=seen.get('HOST_FINAL.json');ended=seen.get('HOST_JOB_EXIT.json')
            if errors or not final or not ended:
                try:
                    delivered=provider_final(adapters.drive,b,case,owned)
                    if delivered:final=delivered;ended=delivered['child_exit']
                except Exception as exc:errors.append(dict(name='PROVIDER_FINAL',error_type=type(exc).__name__))
            if final and ended:
                try:valid_closed(final,ended,b,case,owned)
                except Exception as exc:errors.append(dict(name='CLOSED_IDENTITY',error_type=type(exc).__name__));final=None
            write(run/('OBSERVATION_'+str(number)+'.json'),dict(files=seen,unavailable=errors,epoch=time.time(),worker_failure_inferred=False,control_action='NONE'))
            if final and ended:break
            try:
                present=any(x.endpoint==owned['endpoint'] for x in adapters.client.list_assignments())
                if not present:raise LookupError('Original finite endpoint absent; outcome UNKNOWN, no replay')
            except LookupError:raise
            except Exception:pass
            adapters.wait(min(60,15+5*number))
        write(run/'REMOTE_FINAL.json',final);write(run/'REMOTE_JOB_EXIT.json',ended)
        cloud=final['cloud_result']
        if ended['exit_code']!=0 or cloud.get('child_pass') is not True or cloud.get('terminal_provider_commit') is not True:
            raise RuntimeError('Original finite child or provider commit failed')
        counters=cloud['actual_counters']
        if b['case_kind']=='act_time':
            if any(counters.get(k)!=v for k,v in dict(strict_model_load_returned=2,query_entered=31,query_returned=31,served_action=42,optimizer_updates=0).items()):
                raise ValueError('Actual ACT002 finite counters differ')
            updates=0
        else:
            if counters!=case['acceptance']['actual_call_counts']:raise ValueError('Actual original MX-R4 counters differ')
            updates=8
        ref=cloud['provider'];count=adapters.drive.verify_bytes(ref['file_id'],ref['sha256'],ref['bytes'])
        if count!=ref['bytes']:raise ValueError('Independent full finite artifact byte count differs')
        write(run/'FINITE_ACCEPTANCE.json',dict(status='FINITE_CASE_PASS_RELEASE_PENDING',case_kind=b['case_kind'],
            actual_counters=counters,actual_optimizer_updates=updates,formal_optimizer_updates=0,native_calls=0,
            provider_full_SHA256=True,artifact=ref,endpoint=owned['endpoint'],notebook_uuid=notebook,case_id=case['case_id']))
    finally:runtime.stop()


class Plan:
    guard_identity=staticmethod(guard_identity);private_error=staticmethod(private_error);live_factory=Live
    acceptance_file='FINITE_ACCEPTANCE.json'
    def validate(self,path,ticket_path=None,root=ROOT,require_access=True):
        result=validate(path,ticket_path,root,require_access);self.success_status=PROFILES[result[0]['case_kind']]['success'];return result
    @staticmethod
    def observation(inputs):return None
    execute=staticmethod(execute)
    @staticmethod
    def actual_updates(run):
        path=run/'REMOTE_FINAL.json'
        if not path.is_file():return 'UNKNOWN_NO_SCIENTIFIC_RECEIPT'
        final=read(path);c=final.get('cloud_result',{}).get('actual_counters')
        if not isinstance(c,dict):return 'UNKNOWN_NO_SCIENTIFIC_RECEIPT'
        if final.get('cloud_result',{}).get('child_pass') is not True:
            if c.get('optimizer_updates')==0:return 0  # ACT has no optimizer by construction.
            if c.get('optimizer_returned')==8:return 8  # MX's entire frozen physical budget is confirmed.
            return 'UNKNOWN_PARTIAL_SEE_CONFIRMED_COUNTERS'
        return c.get('optimizer_updates',c.get('optimizer_returned','UNKNOWN_NO_RECEIPT'))
