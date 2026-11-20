"""L's guarded GET-only diagnostic with complete private exception/send evidence.

Run only by B1/L with --output under L's diagnostic report scope. The original
entry, provider control intercepts, production acquire and guard are unchanged.
This independent wrapper does not allocate or repair TLS.
"""
from pathlib import Path
from types import SimpleNamespace
from binding import ROOT,sha,load_module
from diagnostic_live_v3 import DiagnosticLiveV3
from send_diagnostics_v3 import install_send,protected_error

PARENT='reports/colab_maintenance_20261021/runtime/b1_ssl_process_diag/observe_acquire_readonly_v1.py'
PARENT_SHA='cf92e3191e12506ed0fea4c07b56f50e6382fe55e85a2aa902ae483250d899fd'


class GetOnlyEvidence(DiagnosticLiveV3):
    def setup(self,private,**kwargs):
        # An account GET diagnostic must not depend on the expired Drive grant.
        kwargs['closeout_only']=True
        super().setup(private,**kwargs)
        self.client.session.allow_post=False
        auth=self.client.session.session
        refresh=getattr(getattr(auth,'_auth_request',None),'session',None)
        if refresh is not None and refresh is not auth:
            install_send(refresh,Path(private)/'oauth_refresh_send_diagnostics')


def configured_parent():
    path=ROOT/PARENT
    if sha(path)!=PARENT_SHA:raise ValueError('Exact qualified L GET-only diagnostic required')
    module=load_module(path,'b1_private_evidence_readonly_parent')
    original_validate=module.validate
    def validate(*args,**kwargs):
        kwargs['require_access']=False
        return original_validate(*args,**kwargs)
    module.validate=validate
    module.Live=GetOnlyEvidence
    module.error_evidence=SimpleNamespace(record=protected_error)
    return module


if __name__=='__main__':configured_parent().main()
