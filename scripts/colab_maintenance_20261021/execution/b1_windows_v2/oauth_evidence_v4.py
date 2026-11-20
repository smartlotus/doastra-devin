"""Capture the existing AuthorizedSession's distinct OAuth refresh transport."""
from pathlib import Path
from diagnostic_live_v3 import DiagnosticLiveV3
from send_diagnostics_v3 import install_send


class OAuthEvidenceLiveV4(DiagnosticLiveV3):
    def setup(self,private,**kwargs):
        super().setup(private,**kwargs)
        auth=self.client.session.session
        refresh=getattr(getattr(auth,'_auth_request',None),'session',None)
        if refresh is not None and refresh is not auth:
            install_send(refresh,Path(private)/'oauth_refresh_send_diagnostics')
