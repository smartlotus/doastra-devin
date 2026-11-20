"""Local HTTP final parts and exact-release host-only access transition."""
import hashlib
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import io
import json
from pathlib import Path
import tarfile
import threading
import time
import uuid
import requests
from research.pusht_act_pool_20261021.portable_unit.manifest import read,sha
from .output_transport import publish,read_final,PARENT
from .post_release import ReadbackBoundary,ReadbackPaused
from .final_readback import verify,exclusive
from .readback_only import original_closed
from .private_acl import ROOT,FIXTURES,exact
from .access_host import CANONICAL,PRODUCER_SHA


def main():
    root=FIXTURES/('mx_acl_fixture_output_'+uuid.uuid4().hex);root.mkdir(parents=True)
    acl=lambda p,create=False:exact(p,create=create,fixture=True)
    acl(root,create=True)
    objects={};requests_seen=[];clock=[time.time()];delay=[False]
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*a):pass
        def do_PUT(self):
            objects[self.path[1:]]=self.rfile.read(int(self.headers['Content-Length']));requests_seen.append(('PUT',self.path))
            self.send_response(201);self.send_header('Content-Length','0');self.end_headers()
        def do_GET(self):
            block=objects[self.path[1:]];requests_seen.append(('GET',self.path))
            self.send_response(200);self.send_header('Content-Length',str(len(block)));self.end_headers();self.wfile.write(block)
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler);thread=threading.Thread(target=server.serve_forever);thread.start()
    wire=requests.Session();wire.trust_env=False;url=f'http://127.0.0.1:{server.server_port}/'
    class API:
        def __init__(self,access=None):self.access=access
        def verify_bytes(self,key,digest,size,output=None):
            if self.access is not None:assert read(self.access)['access_token'].startswith('fake-')
            h=hashlib.sha256();count=0
            with wire.get(url+key,stream=True,timeout=2) as response:
                response.raise_for_status()
                for block in response.iter_content(1973):
                    if delay[0]:clock[0]+=6;delay[0]=False
                    h.update(block);count+=len(block)
                    if output is not None:output.write(block)
            if count!=size or h.hexdigest()!=digest:raise ValueError('Actual local HTTP object differs')
            return count
    class Store:
        def put(self,path,line,generation,digest,size):
            assert line=='mx01'
            response=wire.put(url+generation,data=Path(path).read_bytes(),timeout=2);response.raise_for_status();response.close()
            API().verify_bytes(generation,digest,size)
            return dict(file_id=generation,line=line,parent_id=PARENT,generation=generation,bytes=size,sha256=digest,tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK')
    class Boundary:
        inflight=False
        def ensure(self):
            if self.inflight:raise ValueError('In-flight renewal forbidden')
    try:
        archive=root/'original.tar'
        with tarfile.open(archive,'x') as tf:
            raw=bytes(range(256))*200;member=tarfile.TarInfo('run/fixture.bin');member.size=len(raw);tf.addfile(member,io.BytesIO(raw))
        ref=publish(archive,root/'parts',Store(),Boundary(),'mx-fixture-final',part_bytes=8192)
        assert all(p['line']=='mx01' and p['parent_id']==PARENT for p in ref['parts'])
        registration=read(ROOT/'plans/act_time_mix_20261021/FORMAL_ACCESS_REGISTRATION_CANDIDATE.json')
        registration.update(binding_state='BOUND',execution_contract_sha256='a'*64,data_manifest_sha256='b'*64,model_manifest_sha256='c'*64)
        active=root/registration['owner_private_active_path'];active.parent.mkdir(parents=True);acl(active.parent,create=True)
        active.write_text(json.dumps(dict(access_token='fake-old',expires_at_epoch=clock[0]+150,scopes=['fixture'])));acl(active)
        class Producer:
            calls=0
            @staticmethod
            def validate_registration(r):assert r['producer_sha256']==PRODUCER_SHA and r['binding_state']=='BOUND'
            @staticmethod
            def export_mx01(audit_path,**kwargs):
                assert kwargs['event_kind']=='save' and kwargs['boundary']['unit_open'] is False
                assert kwargs['boundary']['previous_slot_sha256']==sha(active)
                Producer.calls+=1;p=root/CANONICAL;p.parent.mkdir(parents=True,exist_ok=True)
                p.write_text(json.dumps(dict(access_token='fake-'+str(Producer.calls),expires_at_epoch=clock[0]+1000,scopes=['fixture'])))
                result=dict(status='MX01_ACCESS_V1_READY',access_path=str(p),access_bytes=p.stat().st_size,access_sha256=sha(p),expires_at_epoch=clock[0]+1000)
                Path(audit_path).write_text(json.dumps(result));return result
        context=dict(endpoint='fixture-owned',notebook_uuid='fixture-uuid',contract_sha256='a'*64,owner_thread='01a15f00-70bc-78e2-a595-8e064a81be57')
        released=dict(status='RELEASE_CONFIRMED',endpoint=context['endpoint'],notebook_uuid=context['notebook_uuid'])
        def make(release,folder,**options):
            return ReadbackBoundary(root,registration,active,root/folder,release,context,ref,Producer,API,acl,
                minimum=180,route_mode='DIRECT',object_seconds=5,save_reserve=5,now=lambda:clock[0],**options)
        for release in (dict(released,status='RELEASE_UNKNOWN'),dict(released,endpoint='foreign')):
            try:make(release,'must-not-open')
            except ValueError:pass
            else:raise AssertionError('Unreleased/foreign runtime accepted')
        assert Producer.calls==0
        readback=make(released,'post-release');sink=io.BytesIO()
        proof=read_final(ref,readback.api,readback,sink)
        assert sink.getvalue()==archive.read_bytes() and proof['sha256']==sha(archive) and Producer.calls==1
        activated=read(root/'post-release/postrelease_0001/HOST_ONLY_ACTIVE.json')
        assert activated['VM_slot_readback'] is False and activated['worker_activation_claimed'] is False
        assert read(active)['access_token']=='fake-1'
        readback.inflight=True
        try:readback.ensure()
        except ValueError:pass
        else:raise AssertionError('In-flight post-release renewal accepted')
        readback.inflight=False;clock[0]+=900;readback.ensure()
        assert Producer.calls==2 and read(active)['access_token']=='fake-2'
        try:make(released,'post-release')
        except FileExistsError:pass
        else:raise AssertionError('Readback event directory replayed')
        assert Producer.calls==2
        delay[0]=True
        try:read_final(ref,readback.api,readback,io.BytesIO())
        except TimeoutError:pass
        else:raise AssertionError('Late object read accepted')
        assert not readback.inflight
        resumed=make(released,'post-release',resume=True)
        assert resumed.sequence==2
        request_count=len(requests_seen);stop=root/'STOP';stop.touch()
        paused=make(released,'post-release',resume=True,stop_path=stop)
        try:read_final(ref,paused.api,paused,io.BytesIO())
        except ReadbackPaused:pass
        else:raise AssertionError('STOP did not pause readback')
        assert len(requests_seen)==request_count and Producer.calls==2
        # The production verification path keeps incomplete science separate
        # from successful byte readback, including failures before child start.
        run=root/'run';run.mkdir();private=root/'private';private.mkdir();acl(private,create=True)
        reg=root/'registration.json';reg.write_text(json.dumps(registration))
        b=dict(context,run_dir=str(run),private_dir=str(private),registration_path=str(reg),access_path=str(active),
               scientific_task_id='fixture-task',alias='fixture-alias',post_release_readback=dict(minimum=180,object_seconds=5),
               job=dict(save_reserve_seconds=5),host_evidence_memory_limit_bytes=1024**2)
        final=dict(context,terminal_provider_commit=True,archive_closed_before_publication=True,provider=ref,
                   child_exit=None,scientific_child_started=False,result=dict(actual_optimizer_updates='UNKNOWN_PARTIAL_SEE_CONFIRMED_CALLS'))
        owned=dict(endpoint=context['endpoint'],notebook_uuid=context['notebook_uuid'])
        (run/'STOP').touch();before=len(requests_seen)
        assert verify(root,b,{},owned,final,released,run,private,Producer,API,acl,'DIRECT')==3
        assert len(requests_seen)==before and read(run/'readback_0001/RESULT.json')['status']=='POST_RELEASE_READBACK_PAUSED'
        (run/'STOP').unlink()  # This is an isolated test-owned marker only.
        assert verify(root,b,{},owned,final,released,run,private,Producer,API,acl,'DIRECT')==2
        assert read(run/'readback_0002/FULL_READBACK.json')['sha256']==sha(archive)
        assert not (run/'FORMAL_ACCEPTANCE.json').exists()
        remote_child=dict(pid=123,start_ticks=456,boot_id='fixture-boot')
        remote_exit=dict(child=remote_child,exit_code=2,stdout_closed=True)
        for name,value in {'closed_HOST_OWNER.json':dict(owner=remote_child,endpoint=owned['endpoint'],notebook_uuid=owned['notebook_uuid']),
                           'closed_HOST_JOB_EXIT.json':remote_exit}.items():
            (private/name).write_text(json.dumps(value))
        failed_child=dict(final,child_exit=remote_exit,scientific_child_started=True)
        assert verify(root,b,{},owned,failed_child,released,run,private,Producer,API,acl,'DIRECT')==2
        assert not (run/'FORMAL_ACCEPTANCE.json').exists()
        binding=root/'host.json';ticket=root/'ticket.json';binding.write_text(json.dumps(b));ticket.write_text('{}')
        owned.update(owner_thread=b['owner_thread'],run_id=b['scientific_task_id'],alias=b['alias'],
                     contract_sha256=sha(binding),ticket_sha256=sha(ticket))
        guard=dict(pid=900001,creation_epoch=1);child=dict(pid=900002,creation_epoch=2)
        rows={'BINDING.json':owned,'REMOTE_FINAL.json':final,'RELEASE_BEFORE_FINAL_READBACK.json':released,
              'release_001/RESULT.json':released,'guard/OWNER.json':guard,
              'guard/CONTROLLER_STARTED.json':dict(guard=guard,child=child),
              'guard/CONTROLLER_EXIT.json':dict(child=child,stdout_closed=True,exit_code=2),
              'guard/FINAL.json':dict(status='LOCAL_CONTROLLER_AND_CLOSEOUT_RECORDED')}
        for name,value in rows.items():
            p=run/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value))
        assert original_closed(b,binding,ticket,lambda _:dict(status='ABSENT'))==(owned,final,released)
        for status in ('MATCH','OBSERVATION_UNAVAILABLE'):
            try:original_closed(b,binding,ticket,lambda _:dict(status=status))
            except ValueError:pass
            else:raise AssertionError('Live or unknown owner adopted')
        with exclusive(private/'READBACK.lock'):
            try:
                with exclusive(private/'READBACK.lock'):raise AssertionError('Second readback writer accepted')
            except OSError:pass
        # Persisted unresolved producer event must refuse across process restart,
        # before any new producer call or GET can occur.
        unknown=root/'post-release/postrelease_0003';unknown.mkdir();(unknown/'INTENT.json').write_text('{}')
        before=(Producer.calls,len(requests_seen))
        try:make(released,'post-release',resume=True)
        except (ValueError,FileNotFoundError):pass
        else:raise AssertionError('Unresolved refresh was bypassed on restart')
        assert (Producer.calls,len(requests_seen))==before
        class ForeignStore(Store):
            def put(self,*args):
                result=super().put(*args);result['line']='mainline';return result
        try:publish(archive,root/'foreign-namespace',ForeignStore(),Boundary(),'foreign',part_bytes=8192)
        except ValueError:pass
        else:raise AssertionError('Foreign output namespace accepted')
        result=dict(status='MX_FINAL_SHARDS_POST_RELEASE_LOCAL_HTTP_PASS',parts=len(ref['parts']),requests=len(requests_seen),
                    actual_local_HTTP=True,actual_Windows_ACL=True,fake_producer_generations=Producer.calls,
                    exact_archive_bytes=True,foreign_or_unreleased_refused=True,inflight_renewal_refused=True,
                    late_object_refused=True,duplicate_event_refused=True,foreign_namespace_refused=True,
                    stop_before_GET=True,readback_restart_history_verified=True,unresolved_refresh_restart_refused=True,
                    failure_archive_readback_without_science_acceptance=True,failure_after_child_exit_verified=True,readback_single_writer=True,
                    live_or_unknown_original_owner_refused=True,
                    VM_activation_claimed=False,Google_requests=0,real_grant_reads=0,VM=0,scientific_data=False)
        (root/'RESULT.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(result,fixture=str(root))))
    finally:wire.close();server.shutdown();server.server_close();thread.join()


if __name__=='__main__':main()
