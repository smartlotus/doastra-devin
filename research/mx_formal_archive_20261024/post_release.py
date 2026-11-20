"""Host-only access renewal between verified final parts, after exact VM release."""
import hashlib
import math
from pathlib import Path
import time
from research.pusht_act_pool_20261021.portable_unit.manifest import atomic,read,sha
from research.act_time_mix_20261021.formal_v1.access_exchange import credential,replace_slot
from .access_host import CANONICAL,PRODUCER_SHA
from research.act_time_mix_20261021.formal_v1.output_transport import validate,PARENT


class ReadbackPaused(RuntimeError):pass


class ReadbackBoundary:
    def __init__(self,root,registration,active,private,release,context,provider,producer,api_for_path,acl,
                 *,minimum,route_mode,object_seconds,save_reserve,stop_path=None,resume=False,now=time.time):
        if (release.get('status')!='RELEASE_CONFIRMED'
                or any(release.get(k)!=context.get(k) or not context.get(k) for k in ('endpoint','notebook_uuid'))):
            raise ValueError('Exact released original runtime required before host-only renewal')
        if (context.get('owner_thread')!='01a1697a-601b-7c50-bc59-0cda4d940adf'
                or registration.get('execution_contract_sha256')!=context.get('contract_sha256')
                or registration.get('producer_sha256')!=PRODUCER_SHA):
            raise ValueError('Original formal registration/owner required')
        if type(minimum) not in (int,float) or not math.isfinite(minimum) or not 120<=minimum<=3500:
            raise ValueError('Measured complete-object readback validity required')
        if (type(object_seconds) not in (int,float) or not 0<object_seconds<=480
                or type(save_reserve) not in (int,float) or save_reserve<=0
                or minimum<object_seconds+save_reserve+120):
            raise ValueError('Readback validity must cover bounded GET, read timeout and save reserve')
        validate(provider);producer.validate_registration(registration)
        self.root=Path(root).resolve();self.active=Path(active);self.private=Path(private)
        self.active.resolve().relative_to(self.root);self.private.resolve().relative_to(self.root)
        if self.active.resolve()!=(self.root/registration['owner_private_active_path']).resolve():
            raise ValueError('Only the registered guard active file may be promoted')
        self.registration=registration;self.release=release;self.context=context;self.provider=provider
        self.producer=producer;self.api_for_path=api_for_path;self.acl=acl;self.minimum=minimum
        self.route_mode=route_mode;self.now=now;self.sequence=0;self.failed=False;self.inflight=False
        self.object_seconds=object_seconds;self.save_reserve=save_reserve
        self.stop_path=Path(stop_path) if stop_path else None
        binding=dict(release=release,context=context,provider=provider,registration=registration,
                     route_mode=route_mode,phase='POST_RELEASE_HOST_ONLY')
        if resume:
            acl(self.private)
            if read(self.private/'RELEASE_BINDING.json')!=binding:raise ValueError('Original readback binding differs')
            previous=None
            for number,folder in enumerate(sorted(self.private.glob('postrelease_*')),1):
                if folder.name!=f'postrelease_{number:04}':raise ValueError('Noncontiguous producer history')
                # An intent without a terminal proof stays UNKNOWN. Never create
                # a new refresh event to bypass it after a process restart.
                intent=read(folder/'INTENT.json');audit=read(folder/'S_AUDIT.json');done=read(folder/'HOST_ONLY_ACTIVE.json')
                if (intent.get('context')!=context or intent.get('release')!=release
                        or done.get('context')!=context or done.get('release')!=release
                        or done.get('status')!='POST_RELEASE_HOST_ONLY_ACCESS_READY'
                        or done.get('descriptor_readback')!=provider['descriptor']
                        or audit.get('status')!='MX01_ACCESS_V1_READY'
                        or done.get('active_sha256')!=audit.get('access_sha256')
                        or sha(folder/'candidate.json')!=done.get('active_sha256')
                        or (previous is not None and intent['boundary']['previous_slot_sha256']!=previous)):
                    raise ValueError('Unresolved or foreign post-release producer history')
                previous=done['active_sha256'];self.sequence=number
            if previous is not None and sha(self.active)!=previous:raise ValueError('Active generation differs from terminal history')
        else:
            self.private.mkdir(parents=True,exist_ok=False);acl(self.private,create=True)
            atomic(self.private/'RELEASE_BINDING.json',binding)

    def ensure(self):
        if self.inflight:raise ValueError('No renewal inside a provider object GET')
        if self.stop_path is not None and self.stop_path.exists():raise ReadbackPaused('Post-release readback paused at a complete-object boundary')
        if self.failed:raise RuntimeError('Failed post-release producer event cannot replay')
        value=read(self.active)
        if not math.isfinite(value['expires_at_epoch']):raise ValueError('Actual active expiry invalid')
        if value['expires_at_epoch']>=self.now()+self.minimum:return
        self.sequence+=1;rid=f'postrelease_{self.sequence:04}'
        folder=self.private/rid;folder.mkdir();self.acl(folder,create=True);self.failed=True
        boundary=dict(unit_open=False,pending_objects=0,scientific_write_inflight=False,
                      unit_id=rid,previous_slot_sha256=sha(self.active))
        atomic(folder/'INTENT.json',dict(context=self.context,release=self.release,boundary=boundary,
                                      phase='POST_RELEASE_HOST_ONLY',VM_activation_claimed=False))
        result=self.producer.export_mx01(folder/'S_AUDIT.json',registration=self.registration,boundary=boundary,
                    request_id=rid,event_kind='save',minimum=self.minimum,force_refresh=False,route_mode=self.route_mode)
        if result.get('status')!='MX01_ACCESS_V1_READY':raise ValueError('S post-release export not READY')
        canonical=self.root/CANONICAL
        if Path(result['access_path']).resolve()!=canonical.resolve():raise ValueError('Unexpected canonical access source')
        raw=canonical.read_bytes();expiry=credential(raw,result['access_sha256'],result['access_bytes'],self.minimum,self.now())
        candidate=folder/'candidate.json'
        with candidate.open('xb') as out:out.write(raw);out.flush();__import__('os').fsync(out.fileno())
        self.acl(candidate)
        # Test the actual new credential with an existing immutable descriptor;
        # this is a real full byte/SHA read, not a VM activation assertion.
        ref=self.provider['descriptor'];n=self.api_for_path(candidate).verify_bytes(ref['file_id'],ref['sha256'],ref['bytes'])
        if n!=ref['bytes']:raise ValueError('New host-only access did not verify descriptor bytes')
        if sha(self.active)!=boundary['previous_slot_sha256']:raise ValueError('Guard active generation changed concurrently')
        self.acl(self.active.parent);self.acl(self.active);replace_slot(self.active,raw);self.acl(self.active)
        if sha(self.active)!=result['access_sha256']:raise ValueError('Guard post-release readback differs')
        atomic(folder/'HOST_ONLY_ACTIVE.json',dict(status='POST_RELEASE_HOST_ONLY_ACCESS_READY',context=self.context,
               actual_expiry_epoch=expiry,active_sha256=sha(self.active),descriptor_readback=ref,
               VM_slot_readback=False,worker_activation_claimed=False,release=self.release))
        self.failed=False

    def api(self):
        original=self.api_for_path(self.active);owner=self
        class Bounded:
            def verify_bytes(self,file_id,digest,size,output=None):
                deadline=min(owner.now()+owner.object_seconds,read(owner.active)['expires_at_epoch']-owner.save_reserve)
                class Sink:
                    def write(self,block):
                        if owner.now()>=deadline:raise TimeoutError('Complete-object read deadline reached')
                        if output is not None:return output.write(block)
                        return len(block)
                result=original.verify_bytes(file_id,digest,size,Sink())
                if owner.now()>=deadline:raise TimeoutError('Late complete-object read refused')
                return result
        return Bounded()
