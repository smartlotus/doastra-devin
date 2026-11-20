"""New paired child entry for the existing Root-owned screen supervisor.

No environment preparation, provider operations, credentials, replay or native
episodes. Root passes the real same-VM absolute provider start and supervises
this entire child for at most600s, keeping900s setup+900s closeout within2400s.
"""
import time
ENTRY_STARTED=time.monotonic()
import argparse
import hashlib
import json
import math
from pathlib import Path


class Boundary:
    def __init__(self,provider_started,output,*,clock=time.monotonic,child_started=ENTRY_STARTED):
        self.clock=clock
        if (not math.isfinite(provider_started) or provider_started<0 or
            provider_started>child_started or child_started>clock()):
            raise ValueError('Actual same-VM provider monotonic start required')
        if child_started-provider_started>=900:
            raise TimeoutError('Original900s setup window exhausted before child')
        self.provider_started=provider_started
        self.child_started=child_started
        # Original supervisor's30s shutdown grace stays inside the600s slot.
        self.deadline=min(child_started+570,provider_started+1470)
        output=Path(output)
        self.stop_paths=(output/'STOP',output.parent/'STOP',Path.cwd()/'STOP')
    def ensure(self):
        if any(p.exists() for p in self.stop_paths):raise InterruptedError('SCOPED_OR_PROJECT_STOP')
        if self.clock()>=self.deadline:
            raise TimeoutError('CHILD570_PLUS_SHUTDOWN30_OR_CLOSEOUT900_BOUNDARY')


def load_contract(path):
    contract=json.loads(Path(path).read_bytes())
    canonical={k:v for k,v in contract.items() if k!='candidate_id'}
    if hashlib.sha256(json.dumps(canonical,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()!=contract['candidate_id']:
        raise ValueError('Candidate identity differs')
    b=contract['budget']
    if (b['provider_total_seconds'],b['setup_seconds'],b['whole_child_scientific_window_seconds'],
        b['closeout_reserve_seconds'],b['original_operation_guard_seconds'])!=(2400,900,600,900,300):
        raise ValueError('Root-selected new pair budget differs')
    if (b['supervisor_main_seconds'],b['shutdown_grace_seconds'])!=(570,30):
        raise ValueError('Shutdown grace must stay inside600s child envelope')
    if contract['arms']!=['uniform','dx4']:raise ValueError('Only the new matched pair is allowed')
    return contract


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('inputs','dataset','state','schedule','contract','output'):
        p.add_argument('--'+name,required=True)
    p.add_argument('--provider-started-monotonic',type=float,required=True)
    a=p.parse_args();out=Path(a.output);base=Path(a.inputs)
    boundary=Boundary(a.provider_started_monotonic,out)
    boundary.ensure();contract=load_contract(a.contract)
    # These imports and every backend constructor read consume the same600s clock.
    from research.b1_exposure_screen_20261025.worker import write_new
    out.parent.mkdir(parents=True,exist_ok=True)
    write_new(out.parent/'PAIR_ENTRY_INTENT.json',{
        'candidate_id':contract['candidate_id'],'provider_started_monotonic':a.provider_started_monotonic,
        'child_started_monotonic':ENTRY_STARTED,'scientific_deadline_monotonic':boundary.deadline,
        'provider_total_seconds':2400,'setup_seconds':900,'whole_child_seconds':600,'closeout_seconds':900,
        'supervisor_main_seconds':570,'shutdown_grace_seconds':30,
        'original_operation_guard_seconds':300,'automatic_replay':False})
    backend=None;status={'status':'PREFLIGHT','automatic_replay':False}
    try:
        boundary.ensure()
        from .backend import Backend
        from .pair import run
        expected=json.loads((base/'EXPECTED_MODEL.json').read_bytes())
        backend=Backend(a.dataset,base/'first_inference',expected,base/'environment_source.py',a.state,contract=contract)
        boundary.ensure()
        result=run(a.schedule,out,backend,contract,boundary)
        status.update(status='CHILD_RESULT_SAVED_NOT_PROVIDER_ACCEPTANCE',scientific_status=result['status'])
        return result
    except BaseException as exc:
        status.update(status='FAILED_OR_PARTIAL_NO_REPLAY',error_type=type(exc).__name__)
        raise
    finally:
        if backend is not None:backend.close()
        status['elapsed_from_entry_seconds']=time.monotonic()-ENTRY_STARTED
        write_new(out.parent/'PAIR_ENTRY_TERMINAL.json',status)


if __name__=='__main__':main()
