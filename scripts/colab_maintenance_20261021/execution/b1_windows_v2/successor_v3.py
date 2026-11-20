"""Independent successors retain science and replace only runtime/error interfaces."""
from pathlib import Path
from binding import ROOT,read,sha
from diagnostic_live_v3 import DiagnosticLiveV3
from send_diagnostics_v3 import protected_error

REVISION='SHARED_INIT_QUERY_R6_PARITY_V3'
FILES=('successor_v3.py','successor_prepare_v3.py','successor_entry_v3.py','successor_launch_v3.py',
       'diagnostic_live_v3.py','send_diagnostics_v3.py','kernel_entry_v3.py','runtime_diagnostics.py','error_evidence.py')


def plan_for(path):
    b=read(path)
    if b.get('schema')=='doastra.finite.windows.host_binding.v1':
        from finite_adapter import Plan as Parent
    elif b.get('schema')=='doastra.can.windows.host_binding.v1':
        from can_adapter import Plan as Parent
    else:raise ValueError('Only explicit ACT/MX/Can successors supported')
    class Successor(Parent):
        live_factory=DiagnosticLiveV3
        private_error=staticmethod(protected_error)
        def validate(self,path,ticket_path=None,root=ROOT,require_access=True):
            result=super().validate(path,ticket_path,root,require_access)
            current=result[0]
            if current.get('entry_revision')!=REVISION:raise ValueError('New explicit kernel V3 binding required')
            for name in FILES:
                source=Path(__file__).with_name(name)
                if current['source_sha256'].get(source.relative_to(ROOT).as_posix())!=sha(source):
                    raise ValueError('Successor closure incomplete: '+name)
            if not current.get('supersedes_host_binding_sha256'):raise ValueError('Explicit parent host binding required')
            return result
    return Successor()
