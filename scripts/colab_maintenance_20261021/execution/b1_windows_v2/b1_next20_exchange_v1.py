"""Drive the original B1 R2 exchange from its existing Windows observer loop."""
from pathlib import Path
import sys,time
from binding import ROOT,read,write,sha,load_module
from scripts.colab_maintenance_20261021.runtime.capture import protect
from windows_active_slot_v1 import ActiveSlotReadback

def modules(specs):
    result={}
    for key in ('protocol','offer','bridge','producer'):
        item=specs[key];path=ROOT/item['path']
        if sha(path)!=item['sha256']:raise ValueError('T1 source differs:'+key)
        if key=='offer':
            previous=sys.modules.get('protocol');sys.modules['protocol']=result['protocol']
            try:result[key]=load_module(path,'next20_original_offer')
            finally:
                if previous is None:sys.modules.pop('protocol',None)
                else:sys.modules['protocol']=previous
        else:result[key]=load_module(path,'next20_'+key)
    return result

class Exchange:
    def __init__(self,b,inputs,run,private,base,session,contents,adapters,*,reader_factory=None,fixture_root=None):
        if (reader_factory is not None or fixture_root is not None) and b.get('qualification_only') is not True:raise ValueError('Injected reader/root is fixture-only')
        self.root=Path(fixture_root).resolve() if fixture_root else ROOT
        self.root.relative_to(ROOT)
        self.b=b;self.run=Path(run);self.private=Path(private)/'credential_events';self.private.mkdir();protect(self.private)
        self.base=base;self.session=session;self.contents=contents;self.adapters=adapters
        self.mods=modules(inputs['t1_sources']);self.pending=None;self.events={};self.failed=False;self.counter=0
        self.reader_factory=reader_factory or ActiveSlotReadback
    def fetch(self,remote):
        self.counter+=1;target=self.private/('read_'+str(self.counter)+'.json')
        self.contents.download(self.base+'/'+remote,str(target));return target
    def tick(self,state):
        if self.failed:return 'FAILED_NO_REPLAY'
        rid=self.pending
        if rid is None and state.get('stage')=='NEED_CREDENTIAL':rid=state.get('credential_request')
        if rid is None:return 'NO_EVENT'
        self.mods['protocol'].event_id(rid)
        if rid in self.events and self.events[rid].get('done'):return 'ALREADY_CONFIRMED'
        try:
            if rid not in self.events:
                try:path=self.fetch('T1_REQUEST_'+rid+'.json')
                except FileNotFoundError:return 'WAIT_REQUEST'
                request=read(path);expiry=read(self.b['access_path'])['expires_at_epoch']
                lease=self.b.get('provider_lease_deadline_epoch')
                binding=dict(boundary_protocol=self.mods['protocol'].PROTOCOL,endpoint=self.session.endpoint,
                             hard_deadline_epoch=min(expiry,lease) if lease is not None else expiry,
                             provider_lease_deadline_epoch=lease,deadline_source='ACTUAL_ACTIVE_ACCESS_EXPIRY_OPTIONAL_OBSERVED_PROVIDER')
                if self.b.get('qualification_only') is True:binding['execution_mode']='LOCAL_PROTOCOL_FIXTURE'
                self.mods['protocol'].validate_request(request,binding)
                bridge=self.mods['bridge'].OfferBridge(root=self.root,private=self.private,active_slot=self.b['access_path'],
                    remote_base=self.base,binding=binding,protocol=self.mods['protocol'],offer_module=self.mods['offer'],
                    producer=self.mods['producer'].export_b1,contents=self.contents,protect=protect)
                self.events[rid]=dict(request=request,bridge=bridge,confirmed=False,done=False);self.pending=rid
                bridge.prepare_offer(request,state)  # One claim; no auth/upload replay.
            event=self.events[rid];request=event['request'];bridge=event['bridge']
            if not event['confirmed']:
                try:path=self.fetch('T1_ACTIVE_'+rid+'.json')
                except FileNotFoundError:return 'WAIT_WORKER_ACTIVE'
                active=read(path);offered=read(self.private/rid/('OFFER_'+rid+'.json'))
                status,tier=self.mods['protocol'].mode_status(bridge.binding)
                if (active.get('protocol')!=self.mods['protocol'].PROTOCOL or active.get('status')!=status
                        or active.get('endpoint')!=self.session.endpoint or active.get('request_id')!=rid
                        or active.get('request_sha256')!=request['request_sha256']
                        or active.get('candidate_sha256')!=offered['candidate_sha256']
                        or active.get('active_slot_sha256')!=offered['candidate_sha256']):raise ValueError('Foreign/incorrect ACTIVE receipt')
                proof=active['probe']
                if (proof.get('tier')!=tier or type(proof.get('bytes')) is not int or not 0<proof['bytes']<=8192
                        or not proof.get('file_id') or len(proof.get('sha256',''))!=64):raise ValueError('Exact tiny provider probe required')
                count=self.adapters.drive.verify_bytes(proof['file_id'],proof['sha256'],proof['bytes'])
                if count!=proof['bytes']:raise ValueError('Independent probe incomplete; CONFIRM withheld')
                event['verified_probe']=dict(proof)
                write(self.private/rid/'INDEPENDENT_PROBE_BEFORE_CONFIRM.json',dict(probe=proof,bytes=count,epoch=time.time()))
                reader=self.reader_factory(self.contents,active_slot=self.base+'/private/access.json',deadline=request['deadline_epoch'],
                    owned_session=self.session,endpoint=self.session.endpoint,evidence_dir=self.private/rid/'active_readback')
                bridge.confirm_active(request,path,reader);event['confirmed']=True
            try:path=self.fetch('private/T1_TERMINAL_'+rid+'.json')
            except FileNotFoundError:return 'WAIT_WORKER_TERMINAL'
            terminal=read(path)
            def verify(ref):
                proof=event['verified_probe']
                if any(ref.get(k)!=proof.get(k) for k in ('file_id','sha256','bytes','tier')):
                    raise ValueError('Terminal probe differs from the independently verified pre-CONFIRM proof')
                return proof['bytes']  # Same immutable proof; no second GET.
            # This is the ONLY guard active-file update, after independent probe.
            bridge.accept_terminal(request,terminal,verify)
            event['done']=True;self.pending=None
            write(self.run/('CREDENTIAL_CONFIRMED_'+rid+'.json'),dict(status='ACTIVE_CONFIRMED',request_id=rid,
                  endpoint=self.session.endpoint,candidate_sha256=terminal['candidate_sha256'],
                  actual_expiry_epoch=read(self.b['access_path'])['expires_at_epoch'],independent_probe=terminal['probe']))
            return 'ACTIVE_CONFIRMED'
        except Exception:
            self.failed=True
            raise  # Caller signals STOP and observes original terminal; no replay.
