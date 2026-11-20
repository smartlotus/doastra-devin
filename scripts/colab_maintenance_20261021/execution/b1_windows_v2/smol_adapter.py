"""Smol initial publication CPU diagnostic: direct publication, unchanged probe."""
import json
from pathlib import Path
import time
from binding import ROOT,POLICY,read,sha,write
from consumer import Live,guard_identity,private_error
from host_runner import acquire
from send_diagnostics_v3 import protected_error
from diagnostic_live_v3 import DiagnosticLiveV3

SOURCE='reports/smolvla_initial_pub_cpu_20261022/cloud_run'
OWNER='01a14c8a-1adb-77c2-b608-bcc0d219a0a9'
SCOPE='SMOL-WIN-INITIALPUB-CPU-HOST'
TASK='SMOL_WINDOWS_PUBLICATION_CPU_001'
PUBLICATION='WINDOWS_DIRECT_UPLOAD_READBACK_PRIVATE_PROMOTION'
G1_SHA='bb0c8ab88cd6efbc25c0e608b921da960a2d74c6e7be56e6cb11d115c3346ad4'
G1_DIGEST='1d61553fc3937aba8c9567d1f9b3070ba01a772edb9047b19c9ff18f840bb3b4'
FILES={'G1_CONTRACT.json':G1_SHA,'cpu_probe.py':'cf567d7fa51788b450de62dfcc76214c1dfac3e7a3702f6d7b59b81b48f1f1cf',
 'api_storage.py':'185e538bb29a28d0f6a7860fd83619345bc59050f5b578a0d38c166913d5aff5',
 'INPUT_BINDINGS.json':'dcd1ee9f6204718e0f4a9d742c0b46b44ee52d4bb4e48035949c5208e178a653',
 'NAMESPACE.json':'c2ce42e82d6a11b60a6da62d4455b7a07c6834c3aa851af65c5bac25d6d8b086'}
DRIVE='webhelp/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/drive_transport_20261021/drive_transport.py'
DRIVE_SHA='77961ab7581281f27f08dd2dbf61a9e7525c808a9e5dde5867a7f20b60eb59aa'


def source_inputs(root=ROOT):
    root=Path(root)
    for name,digest in FILES.items():
        if sha(root/SOURCE/name)!=digest:raise ValueError('Original Smol CPU source differs: '+name)
    if sha(root/DRIVE)!=DRIVE_SHA:raise ValueError('Original Smol Linux Drive transport differs')
    contract=read(root/SOURCE/'G1_CONTRACT.json')
    if contract['contract_digest']!=G1_DIGEST or contract['workload']!={'initial_publication_attempts':1,'provider_1024byte_probes':1,
            'model_constructions':0,'optimizer_updates':0,'environment_installs':0,'large_asset_downloads':0}:
        raise ValueError('Exact parent CPU-only workload required')
    # Real original configuration parser, without invoking signal/worker/main.
    from binding import load_module
    probe=load_module(root/SOURCE/'cpu_probe.py','smol_original_cpu_probe_configuration')
    probe.configuration(root/SOURCE)
    return contract


def validate(path,ticket_path=None,root=ROOT,require_access=True):
    root=Path(root);b=read(path);c=source_inputs(root)
    if (b.get('schema')!='doastra.smol.windows.cpu_host_binding.v2' or b.get('scope')!=SCOPE or b.get('owner_thread')!=OWNER
            or b.get('scientific_task_id')!=TASK or b.get('ownership_revision')!='REJECT_PREEXISTING_ENDPOINT_V2'
            or b.get('parent_contract_sha256')!=G1_SHA or b.get('parent_contract_digest')!=G1_DIGEST
            or b.get('publication_model')!=PUBLICATION or b.get('policy_mode')!=POLICY
            or b.get('entry_revision')!='SHARED_INIT_QUERY_R6_PARITY_V3'
            or b.get('user_time_cap')!='NO_USER_CAP' or b.get('user_CU_cap')!='NO_USER_CAP'
            or b.get('sdk_request')!={'variant':'DEFAULT','accelerator':'NONE','shape':0} or b.get('alias')!=c['alias']):
        raise ValueError('Exact Smol new CPU direct-publication host revision required')
    for name,digest in b['source_sha256'].items():
        p=(root/name).resolve();p.relative_to(root.resolve())
        if sha(p)!=digest:raise ValueError('Smol host closure changed: '+name)
    for key in ('run_dir','private_dir','access_path','sdk_credential_path'):Path(b[key]).resolve().relative_to(root.resolve())
    if b.get('qualification_only') is False and (Path(b['canonical_project_root']).resolve()!=root or not (root/'.git').exists()):
        raise ValueError('Original canonical project/shared lock required')
    if require_access:
        token=read(b['access_path'])
        if set(token)!={'access_token','expires_at_epoch','scopes'} or token['expires_at_epoch']<=time.time()+300:
            raise ValueError('Fresh immutable S access-only snapshot required')
    if ticket_path:
        expected=dict(status='SMOL_WINDOWS_PUBLICATION_CPU_ADMITTED',scope=SCOPE,task_id=TASK,owner_thread=OWNER,
            host_binding_sha256=sha(path),parent_contract_sha256=G1_SHA,parent_contract_digest=G1_DIGEST,
            publication_model=PUBLICATION,resource_policy_mode=POLICY,user_time_cap='NO_USER_CAP',user_CU_cap='NO_USER_CAP',
            hardware='CPU',accelerator='NONE')
        if any(read(ticket_path).get(k)!=v for k,v in expected.items()):raise ValueError('New exact Smol CPU ticket required')
    return b,c,c


def execute(b,contract,parent,guard,observation,run,private,provider,capture,adapters,binding_path,ticket_path):
    owned=acquire(b,guard,run,provider,capture,adapters,binding_path,ticket_path,validate)
    session=adapters.store.get(b['alias']);notebook=owned['notebook_uuid'];base='/content/smol_windows_pub_'+notebook.replace('-','')
    if session is None or session.endpoint!=owned['endpoint']:raise ValueError('Owned Smol alias/endpoint differs')
    client=adapters.contents(session);runtime=adapters.runtime(session)
    def call(code,label):
        outputs=runtime.execute_code(code,timeout=60);write(private/(label+'_OUTPUTS.json'),dict(outputs=outputs))
        if any(v.get('output_type')=='error' for v in outputs):raise RuntimeError(label+' remote error; exact private outputs retained')
    def stage(name,**values):write(run/('PUBLICATION_'+name+'.json'),dict(stage=name,endpoint=owned['endpoint'],epoch=time.time(),**values))
    try:
        write(run/'INIT_DISPATCH_INTENT.json',dict(endpoint=owned['endpoint'],notebook_uuid=notebook,base=base,epoch=time.time()))
        call('from pathlib import Path\nimport os\nb=Path('+repr(base)+');assert not b.exists();b.mkdir();(b/".private").mkdir(mode=0o700);os.chmod(b/".private",0o700)\n','REMOTE_CREATE')
        for name in FILES:
            source=ROOT/SOURCE/name;client.upload(str(source),base+'/'+name);target=private/('READBACK_'+name)
            client.download(base+'/'+name,str(target))
            if sha(target)!=FILES[name]:raise ValueError('Original Smol upload differs: '+name)
        for source,name in [(ROOT/DRIVE,'drive_transport.py'),(Path(__file__).with_name('smol_launcher.py'),'smol_launcher.py')]:
            client.upload(str(source),base+'/'+name);target=private/('READBACK_'+name);client.download(base+'/'+name,str(target))
            if sha(target)!=sha(source):raise ValueError('Smol bootstrap roundtrip differs')
        lease=dict(alias=contract['alias'],endpoint=owned['endpoint'],notebook_uuid=notebook,
            allocation_start_epoch=owned['requested_epoch'],actual_access_expiry_epoch=read(b['access_path'])['expires_at_epoch'],
            provider_lease='NOT_EXPOSED_BY_INSTALLED_SDK')
        write(private/'LEASE.json',lease);client.upload(str(private/'LEASE.json'),base+'/LEASE.json')
        context=dict(owner_thread=OWNER,task_id=TASK,notebook_uuid=notebook,endpoint=owned['endpoint'],
            parent_contract_sha256=G1_SHA,publication_model=PUBLICATION)
        write(private/'HOST_CONTEXT.json',context);client.upload(str(private/'HOST_CONTEXT.json'),base+'/HOST_CONTEXT.json')
        digest=sha(b['access_path']);candidate=base+'/.private/access_candidate_'+digest+'.json';destination=base+'/.private/access.json'
        stage('INTENT',attempts=1,publication_model=PUBLICATION,old_CLI_promotion_reproduced=False)
        client.upload(b['access_path'],candidate);stage('CANDIDATE_UPLOADED')
        client.download(candidate,str(private/'CANDIDATE_READBACK.json'))
        if sha(private/'CANDIDATE_READBACK.json')!=digest:raise ValueError('Candidate full-byte SHA differs')
        stage('CANDIDATE_READBACK',bytes=Path(b['access_path']).stat().st_size,sha256=digest)
        code=('from pathlib import Path\nimport os,stat,hashlib,json\nsrc=Path('+repr(candidate)+');dst=Path('+repr(destination)+')\n'
            'assert hashlib.sha256(src.read_bytes()).hexdigest()=='+repr(digest)+'\nassert not dst.exists()\nos.replace(src,dst)\n'
            'os.chmod(dst.parent,0o700);os.chmod(dst,0o600)\n'
            'with (dst.parent.parent/"PUBLICATION_SLOT.json").open("x") as f:json.dump(dict(stage="PRIVATE_SLOT_COMMITTED",sha256=hashlib.sha256(dst.read_bytes()).hexdigest(),bytes=dst.stat().st_size,directory_mode=stat.S_IMODE(dst.parent.stat().st_mode),slot_mode=stat.S_IMODE(dst.stat().st_mode)),f);f.flush();os.fsync(f.fileno())\n')
        stage('PROMOTION_INTENT',no_replay=True)
        try:call(code,'PRIVATE_PROMOTION')
        except Exception as exc:stage('PROMOTION_OUTCOME_UNKNOWN',error_type=type(exc).__name__,reexec=False)
        # Read-only proof after a possibly lost response. Never re-promote.
        client.download(base+'/PUBLICATION_SLOT.json',str(private/'PUBLICATION_SLOT.json'))
        marker=read(private/'PUBLICATION_SLOT.json');client.download(destination,str(private/'FINAL_SLOT_READBACK.json'))
        if (sha(private/'FINAL_SLOT_READBACK.json')!=digest or marker.get('sha256')!=digest
                or marker.get('bytes')!=Path(b['access_path']).stat().st_size
                or marker.get('directory_mode')!=0o700 or marker.get('slot_mode')!=0o600):
            raise ValueError('Actual final private slot/mode/readback not proven')
        stage('FINAL_SLOT_READBACK',decision='PUBLISHED_READBACK_TRUE',private_mode='0700/0600',sha256=digest)
        write(run/'PUBLICATION_DECISION.json',dict(sync_allowed=True,published_readback=True,credential_renewed=False,
            publication_model=PUBLICATION,endpoint=owned['endpoint'],old_R2C_status_unchanged=True))
        code=('import subprocess,sys\nfrom pathlib import Path\nb=Path('+repr(base)+')\n'
            'log=(b/"launcher_stdout.log").open("xb")\np=subprocess.Popen([sys.executable,"-B",str(b/"smol_launcher.py"),str(b)],cwd=b,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)\nprint(p.pid)\n')
        write(run/'COMPUTE_DISPATCH_INTENT.json',dict(endpoint=owned['endpoint'],notebook_uuid=notebook,provider_probes=1,probe_bytes=1024,models=0,optimizer=0,epoch=time.time()))
        try:call(code,'CPU_PROBE_DISPATCH')
        except Exception as exc:write(run/'DISPATCH_OUTCOME_UNKNOWN.json',dict(error_type=type(exc).__name__,reexec=False,epoch=time.time()))
        number=0
        while True:
            if (run/'STOP').exists() or (run/'guard/GUARD_STOP_REQUEST.json').exists():raise RuntimeError('Original owner STOP/credential guard')
            if time.time()+120>=read(b['access_path'])['expires_at_epoch']:raise RuntimeError('Actual Smol short expiry; retain UNKNOWN')
            number+=1;seen={};errors=[]
            for name in ('HOST_FINAL.json','HOST_JOB_EXIT.json','CPU_PROBE.json','CPU_PROBE_COMMITTED.json','FINAL.json'):
                try:
                    target=private/('OBS_'+str(number)+'_'+name);client.download(base+'/'+name,str(target));seen[name]=read(target)
                except Exception as exc:errors.append(dict(name=name,error_type=type(exc).__name__))
            final=seen.get('HOST_FINAL.json');ended=seen.get('HOST_JOB_EXIT.json')
            expected=dict(owner_thread=OWNER,task_id=TASK,notebook_uuid=notebook,endpoint=owned['endpoint'],parent_contract_sha256=G1_SHA,publication_model=PUBLICATION)
            if final and ended:
                if (any(final.get(k)!=v for k,v in expected.items()) or final.get('child_exit')!=ended
                        or ended.get('stdout_closed') is not True or ended['child']['boot_id']!=final.get('remote_boot_id')):
                    errors.append(dict(name='CLOSED_IDENTITY',error_type='WrongOriginalScope'));final=None
            write(run/('OBSERVATION_'+str(number)+'.json'),dict(files=seen,unavailable=errors,worker_failure_inferred=False,control_action='NONE',epoch=time.time()))
            if final and ended:break
            try:
                if not any(v.endpoint==owned['endpoint'] for v in adapters.client.list_assignments()):raise LookupError('Smol exact endpoint absent; no replay')
            except LookupError:raise
            except Exception:pass
            adapters.wait(min(30,5+number*5))
        write(run/'REMOTE_FINAL.json',final);write(run/'REMOTE_JOB_EXIT.json',ended)
        result=final['probe_final']
        if ended['exit_code']!=0 or result.get('status')!='COMPLETE' or any(result.get(k)!=0 for k in ('models','optimizer','large_assets')):
            raise RuntimeError('Original CPU probe closed failed/UNKNOWN, not training')
        if result.get('endpoint')!=owned['endpoint'] or result.get('initial_slot_sha256')!=digest:raise ValueError('Probe slot/endpoint identity differs')
        ref=result['provider_probe'];evidence=result['evidence_provider_receipt']
        if ref.get('bytes')!=1024 or ref.get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK':raise ValueError('Actual1024B provider receipt missing')
        if adapters.drive.verify_bytes(ref['file_id'],ref['sha256'],1024)!=1024:raise ValueError('Independent probe full bytes differ')
        if adapters.drive.verify_bytes(evidence['file_id'],evidence['sha256'],evidence['bytes'])!=evidence['bytes']:raise ValueError('Small evidence full bytes differ')
        write(run/'SMOL_ACCEPTANCE.json',dict(status='SMOL_INITIAL_PUBLICATION_CPU_PASS_RELEASE_PENDING',publication_model=PUBLICATION,
            initial_publication_attempts=1,provider_1024byte_probes=1,provider_probe=ref,evidence=evidence,
            actual_optimizer_updates=0,model_constructions=0,environment_installs=0,large_assets=0,training_qualified=False,
            endpoint=owned['endpoint'],notebook_uuid=notebook))
    finally:runtime.stop()


class Plan:
    validate=staticmethod(validate);guard_identity=staticmethod(guard_identity);private_error=staticmethod(protected_error);live_factory=DiagnosticLiveV3
    execute=staticmethod(execute);acceptance_file='SMOL_ACCEPTANCE.json';success_status='SMOL_INITIAL_PUBLICATION_CPU_PASS_RELEASED'
    @staticmethod
    def observation(inputs):return None
    @staticmethod
    def actual_updates(run):return 0 if (run/'REMOTE_FINAL.json').exists() else 'UNKNOWN_NO_CLOSED_RECEIPT'
