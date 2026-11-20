"""Hooks for root's existing exact-version observer; no new polling loop."""
import json
from pathlib import Path
from research.pusht_act_pool_20261021.portable_unit.manifest import read,sha,atomic
from research.mx_kaggle_20261026.private_exchange001.host import HostSession


class Hook:
    def __init__(self,root,launch_config,expected_sha,host_template,host_template_sha,output):
        if sha(launch_config)!=expected_sha or sha(host_template)!=host_template_sha:
            raise ValueError('Root-frozen configs required')
        self.launch=read(launch_config);self.template=read(host_template)
        self.root=root;self.output=Path(output);self.session=None;self.identity=None

    def observe_verified_line(self,line):
        # Caller must verify the exact submitted kernel numeric ID/version/source.
        # This hook does not infer that identity from log text.
        try:value=json.loads(line)
        except (ValueError,TypeError):return None
        if isinstance(value,dict) and set(value)=={'mx_boot'}:
            identity=value['mx_boot'];cfg=self.launch
            if (identity['nonce']!=cfg['nonce'] or identity['endpoint']!=cfg['kernel_ref']+'@'+cfg['nonce']
                or identity['provider_deadline_epoch']>cfg['not_after_epoch'] or not identity['boot_id']):
                raise ValueError('Foreign boot identity')
            if self.identity is not None:
                if self.identity!=identity:raise ValueError('Changed boot after observer binding')
                return 'ALREADY_BOUND'
            host=dict(self.template,endpoint=identity['endpoint'],boot_id=identity['boot_id'],logical_base=cfg['logical_base'],
                contract_sha256='f6060a1f5ef8c8e87cf36fa34712eb8b056b46e076af1040ef779dcab1cc17dd',
                remote_exchange_base=cfg['logical_base']+'/exchange',remote_private=cfg['logical_base']+'/private',
                remote_active_path=cfg['logical_base']+'/private/access.json',save_reserve_seconds=180,
                next_unit_validity_seconds=dict.fromkeys(('initial','checkpoint','episode','save'),2700))
            atomic(self.output,host)
            self.session=HostSession(self.root,self.output,sha(self.output));self.identity=identity
            return 'HOST_BOUND_TO_ACTUAL_BOOT'
        if self.session is None:
            if isinstance(value,dict) and 'mx_boundary_request_id' in value:raise ValueError('Boundary before exact boot binding')
            return None
        return self.session.observe_line(line)

    def tick(self,request_id):
        if self.session is None:raise ValueError('No exact boot bound')
        return self.session.tick(request_id)
