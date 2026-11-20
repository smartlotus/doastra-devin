"""New consumer facade: retain existing sessions and capture failures at real IO."""
from pathlib import Path
from consumer import Live
from send_diagnostics_v3 import install_send,protected_error
import transport


class DiagnosticLiveV3(Live):
    def setup(self,private,**kwargs):
        self.client=None;self.store=None;self.drive=None
        try:
            super().setup(private,**kwargs)
            authorized=getattr(self.client.session,'session',None)
            if authorized is not None:install_send(authorized,Path(private)/'account_send_diagnostics')
        except BaseException as error:
            protected_error(private,'CONTROLLER_ERROR',error)
            # Do not call configure/refresh again from the exception handler or
            # overwrite a valid existing session with an uninitialized variable.
            raise
    def runtime(self,session):
        from kernel_entry_v3 import open_runtime
        private=Path(self.binding['private_dir'])/'kernel_entry_v3'
        http=transport.plain_session();install_send(http,private/'http_send_diagnostics')
        return open_runtime(session,private,http_session=http)
