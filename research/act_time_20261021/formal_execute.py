"""Formal host deployment on shared acquire/release and ReadbackLiveV6."""
import json
from pathlib import Path,PurePosixPath
import time
from .formal_contract import read,file_sha
from .formal_ledger import durable_new
from .formal_host import ROOT,OWNER,TASK,shared,validate,verify_final
from .formal_access import service,PROTOCOL,remote


def execute(b,inputs,contract,guard,observation,run,private,provider,capture,adapters,binding_path,ticket_path,*,acquire_fn=None):
    shared()
    from host_runner import acquire
    from binding import load_module
    import transport
    run=Path(run);private=Path(private)
    if (run/'STOP').exists() or (run/'guard/GUARD_STOP_REQUEST.json').exists():
        raise RuntimeError('STOP before allocation; no new work')
    owned=(acquire_fn or acquire)(b,guard,run,provider,capture,adapters,binding_path,ticket_path,validate)
    session=adapters.store.get(b['alias'])
    if session is None or session.endpoint!=owned['endpoint']:raise ValueError('Exact original session missing')
    base='/content/act_formal36_'+owned['notebook_uuid'].replace('-','')
    client=adapters.contents(session);runtime=adapters.runtime(session)
    identity=dict(task_id=TASK,owner_thread=OWNER,endpoint=owned['endpoint'],notebook_uuid=owned['notebook_uuid'],
                  contract_sha256=inputs['contract_sha256'])
    access_identity=dict(protocol=PROTOCOL,scope_id=TASK,owner_thread=OWNER,contract_sha256=inputs['contract_sha256'],
        data_manifest_sha256=inputs['data_manifest_sha256'],model_manifest_sha256=inputs['model_manifest_sha256'],
        endpoint=owned['endpoint'],notebook_uuid=owned['notebook_uuid'],namespace_parent_id='1XDCGsy9P7yiXsJpkWCkG40AdZX9qRlKO')
    def call(code,label):
        outputs=runtime.execute_code(code,timeout=60)
        durable_new(private/(label+'_OUTPUTS.json'),dict(outputs=outputs))
        if any(x.get('output_type')=='error' for x in outputs):raise RuntimeError('Remote '+label+' failed; private output retained')
    try:
        durable_new(run/'INIT_DISPATCH_INTENT.json',dict(identity,base=base,epoch=time.time()))
        call('from pathlib import Path\nb=Path('+repr(base)+');assert not b.exists();b.mkdir();(b/"private").mkdir(mode=0o700)\n','CREATE')
        for name,asset in inputs['bootstrap'].items():
            source=Path(b.get('project_root',ROOT))/asset['path']
            if file_sha(source)!=asset['sha256']:raise ValueError('Bootstrap changed before upload')
            client.upload(str(source),remote(base,name));target=private/('READBACK_'+name)
            client.download(remote(base,name),str(target))
            if file_sha(target)!=asset['sha256']:raise ValueError('Bootstrap full-byte readback differs')
        client.upload(b['access_path'],remote(base,'private/access.json'))
        back=private/'ACCESS_READBACK.json';client.download(remote(base,'private/access.json'),str(back))
        if file_sha(back)!=file_sha(b['access_path']):raise ValueError('Initial access bytes differ')
        cfg=dict(inputs['cloud_config'],**identity,status='FROZEN_ACT_FORMAL36_READY')
        durable_new(private/'BOOT_CONFIG.json',cfg);client.upload(str(private/'BOOT_CONFIG.json'),remote(base,'BOOT_CONFIG.json'))
        config_back=private/'BOOT_CONFIG_READBACK.json';client.download(remote(base,'BOOT_CONFIG.json'),str(config_back))
        if file_sha(config_back)!=file_sha(private/'BOOT_CONFIG.json'):raise ValueError('Final deployment config readback differs')
        durable_new(run/'COMPUTE_DISPATCH_INTENT.json',dict(identity,epoch=time.time(),formal_episodes=36))
        code=('import subprocess,sys\nfrom pathlib import Path\nb=Path('+repr(base)+')\n'
              'out=(b/"launcher-stdout.log").open("xb")\n'
              'p=subprocess.Popen([sys.executable,"-B",str(b/"launcher.py"),"--base",str(b)],cwd=b,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)\nprint(p.pid)\n')
        try:call(code,'COMPUTE')
        except Exception as exc:durable_new(run/'DISPATCH_OUTCOME_UNKNOWN.json',dict(error_type=type(exc).__name__,reexec=False))
        done_access=set();n=0
        def producer(audit,minimum):
            item=inputs['access_producer'];path=Path(b.get('project_root',ROOT))/item['path']
            if file_sha(path)!=item['sha256']:raise ValueError('S exporter source differs')
            module=load_module(path,'act_formal_S_exporter')
            target=Path(b.get('project_root',ROOT))/'.runtime/drive_transport_20261021/private/short/access-act_time.json'
            result=module.export(target,audit,minimum=minimum)
            if result.get('status')!='ACCESS_ONLY_EXPORTED_ACTUAL_PROVIDER_METADATA_PASS' or file_sha(target)!=result['target_sha256']:
                raise ValueError('Actual S export failed; no login/refresh retry')
            return target
        while True:
            n+=1
            def fetch(name):
                target=private/(str(n)+'_'+name);client.download(remote(base,name),str(target));return read(target)
            stopping=(run/'STOP').exists() or (run/'guard/GUARD_STOP_REQUEST.json').exists()
            if stopping:
                if not (run/'STOP_UPLOADED.json').exists():
                    (private/'STOP').touch();client.upload(str(private/'STOP'),remote(base,'STOP'))
                    durable_new(run/'STOP_UPLOADED.json',dict(epoch=time.time()))
            try:request=fetch('ACCESS_REQUEST.json')
            except FileNotFoundError:request=None
            if request is not None and request['request_id'] not in done_access and not stopping:
                rid=request['request_id']
                class CandidateReader:
                    def verify_bytes(self,*args):
                        candidate=private/'access_exchange'/rid/'CANDIDATE.json'
                        # Candidate auth is essential when the old grant is already expired.
                        drive=adapters.drive_module.create(Path(b.get('project_root',ROOT))/b['drive_transport_path'],
                            b['original_drive_transport_sha256'],candidate,session=transport.plain_session())
                        return drive.verify_bytes(*args)
                if service(request,identity=access_identity,base=base,private=private,guard_access=b['access_path'],
                           contents=client,drive=CandidateReader(),producer=producer):done_access.add(rid)
            try:ended=fetch('HOST_JOB_EXIT.json')
            except FileNotFoundError:ended=None
            if ended is not None:
                try:final=fetch('HOST_FINAL.json')
                except FileNotFoundError:
                    # Exit can precede the wrapper's final file by one observation.
                    if n>1 and (run/'EXIT_SEEN.json').exists():raise RuntimeError('Closed child without final; no reexecution')
                    durable_new(run/'EXIT_SEEN.json',ended);adapters.wait(1);continue
                break
            durable_new(run/('OBSERVATION_'+str(n)+'.json'),dict(identity,access_completed=len(done_access),epoch=time.time(),worker_failure_inferred=False))
            adapters.wait(5 if request is not None and request['request_id'] not in done_access else 15)
        durable_new(run/'REMOTE_FINAL.json',final);durable_new(run/'REMOTE_JOB_EXIT.json',ended)
        if any(final.get(k)!=v or ended.get(k)!=v for k,v in identity.items()):raise ValueError('Foreign final/exit')
        ref=final.get('artifact')
        if ref:
            target=private/'FORMAL_ARTIFACT.tar'
            with target.open('xb') as f:count=adapters.drive.verify_bytes(ref['file_id'],ref['sha256'],ref['bytes'],f)
            if count!=ref['bytes'] or file_sha(target)!=ref['sha256']:raise ValueError('Independent final artifact bytes differ')
            durable_new(run/'ARTIFACT_READBACK.json',dict(artifact=ref,path=str(target),full_SHA256=True))
        accepted=verify_final(final,ended,contract,identity)
        durable_new(run/'FORMAL_ACCEPTANCE.json',dict(accepted,independent_full_SHA256_readback=True,**identity))
    finally:runtime.stop()
