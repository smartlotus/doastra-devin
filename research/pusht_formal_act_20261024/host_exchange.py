"""Restore confirmed mailbox state without repeating a credential producer."""
from pathlib import Path
from research.pusht_dataset192_export_fix_20261023.boundary import HostBoundary, read, sha, match


class ResumableHostBoundary(HostBoundary):
    def restore(self):
        for folder in sorted(self.private.glob('boundary_*')):
            if not folder.is_dir(): continue
            rid=folder.name
            if not rid[9:].isdigit(): raise ValueError('Invalid original exchange directory')
            request=read(folder/'REQUEST.json'); match(request,self.context,rid)
            # No producer call or upload occurs here. Missing remote evidence
            # leaves the original event ambiguous instead of replaying it.
            offer=read(folder/'OFFER.json'); match(offer,self.context,rid)
            if sha(folder/'access.json')!=offer['sha256']: raise ValueError('Original access generation changed')
            state='OFFERED'
            for local,prefix in (('OFFER.json','OFFER'),('CONFIRM.json','CONFIRM'),('READY.json','READY')):
                path=folder/local
                if not path.is_file(): break
                value=read(path); match(value,self.context,rid)
                if value.get('sha256')!=offer['sha256'] or value.get('expires_at_epoch')!=offer['expires_at_epoch']:
                    raise ValueError('Original exchange generation differs')
                observed=self.receive(prefix+'_'+rid+'.json',folder/('RECOVERY_'+prefix+'.json'))
                if observed!=value: raise ValueError('Remote exchange differs from original intent')
                state={'OFFER':'OFFERED','CONFIRM':'CONFIRMED','READY':'READY'}[prefix]
            self.events[rid]=state
        return dict(self.events)
