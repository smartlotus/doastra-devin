"""Root-host event consumer for original MX Exchange; no watcher or allocation."""
import io
import json
from pathlib import Path
from research.pusht_act_pool_20261021.portable_unit.manifest import read,sha
from research.mx_formal_archive_20261024.access_host import Exchange
from .binding import HostContents,request_id
from .mailbox import MXDriveContents,PARENT,API


class HostSession:
    def __init__(self, project_root, config_path, expected_sha):
        if sha(config_path)!=expected_sha:raise ValueError('Root-frozen host config required')
        self.config=read(config_path);cfg=self.config
        from research.act_time_mix_20261021.formal_v1.private_acl import exact
        from research.act_time_kaggle_20261026.revision005.windows_store_bridge import windows_transport
        from research.mx_formal_archive_20261024 import access_producer
        # Use the original protected MX owner tree and original registered working slot.
        exact(Path(cfg['guard_active_path']).parent);exact(cfg['guard_active_path'])
        tr=windows_transport();auth=tr.ShortAuth(cfg['guard_active_path'])
        private=Path(cfg['host_private']);private.mkdir(parents=True,exist_ok=False);exact(private,create=True)
        namespace=read(cfg['namespace_path'])
        if sha(cfg['namespace_path'])!=access_producer.NAMESPACE_SHA or namespace['parent_id']!=PARENT:
            raise ValueError('Original MX namespace source required')
        store=tr.Store(tr.DriveAPI(auth),private=private/'store');store.bind_namespace(namespace,'mx01')
        self.mailbox=MXDriveContents(store,cfg['logical_base'],cfg['boot_id'])
        if cfg['remote_exchange_base']!=cfg['logical_base']+'/exchange' or cfg['remote_private']!=cfg['logical_base']+'/private':
            raise ValueError('Worker/host logical roots must match')
        self.contents=HostContents(self.mailbox,cfg['remote_active_path'])
        def verify_probe(proof):
            if proof.get('parent_id')!=PARENT or proof.get('line')!='mx01' or not 0<proof.get('bytes',0)<=8192:
                raise ValueError('Exact original MX probe required')
            response=store.api.request('GET',API+'files/'+proof['file_id'],params={'fields':'id,size,parents,appProperties'})
            try:meta=response.json()
            finally:response.close()
            if (meta.get('id')!=proof['file_id'] or int(meta.get('size',-1))!=proof['bytes']
                    or PARENT not in meta.get('parents',[]) or meta.get('appProperties',{}).get('sha256')!=proof['sha256']
                    or meta.get('appProperties',{}).get('doastra_line')!='mx01'):
                raise ValueError('Actual independent MX probe metadata differs')
            return store.api.verify_bytes(proof['file_id'],proof['sha256'],proof['bytes'],io.BytesIO())
        self.exchange=Exchange(project_root,cfg,self.contents,access_producer,verify_probe,exact)

    def tick(self,rid):
        return self.contents.tick(self.exchange,request_id(rid))

    def observe_line(self,line):
        """Caller must have bound the log stream to its exact provider version.

        Call tick again for a pending ID on the existing bounded host loop; one
        notification does not mean all original handshake phases are complete.
        """
        try:value=json.loads(line)
        except (ValueError,TypeError):return None
        if not isinstance(value,dict) or set(value)!={'mx_boundary_request_id'}:return None
        return self.tick(value['mx_boundary_request_id'])
