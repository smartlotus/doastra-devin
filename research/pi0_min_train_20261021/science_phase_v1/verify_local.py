"""Synthetic file proofs only; no production data/model/native/provider calls."""
import argparse
import json
from pathlib import Path
import tempfile
from .proofs import Proofs,writer
from .pipeline import base_ready
from .runtime import Boundary
from research.pi0_min_train_20261021.science_train_v1.state import SYNTHETIC
from research.pi0_min_train_20261021.science_train_v1.verify_interfaces import SyntheticProvider
from research.pi0_min_train_20261021.science_next.durable import write
from research.pi0_min_train_20261021.core import sha


def main():
    import time
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args()
    checks=[];identity={'synthetic_fixture':True};roots=list(range(6))
    with tempfile.TemporaryDirectory(prefix='pi0_phase_proofs_') as temporary:
        root=Path(temporary);provider=SyntheticProvider(root/'provider')
        proofs=Proofs(root,identity,provider,SYNTHETIC)
        with writer(root,identity):
            try:
                with writer(root,identity):raise AssertionError('Second writer acquired same run')
            except OSError:pass
        checks.append('OS lock refuses concurrent writer; no stale-PID assumption')
        directory=root/'official_Base_common_stats';directory.mkdir()
        files=[];rows=[]
        for n in roots:
            for condition in ('home','target_x_p030'):
                unit=directory/(str(n)+'_'+condition);unit.mkdir()
                row=dict(root=n,condition=condition,status='VALID_FAILURE',synthetic=True,
                         identity=dict(identity,endpoint='official_Base_common_stats'),
                         initial_fingerprint='synthetic-'+str(n)+'-'+condition,pending_native_transaction=None)
                write(unit/'RESULT.json',row)
                (unit/'EVENTS.jsonl').write_text('{"synthetic":true}\n')
                try:proofs.unit(unit,{'root':n})
                except FileNotFoundError:pass
                else:raise AssertionError('Missing CLOSED accepted')
                write(unit/'CLOSED.json',dict(status=row['status'],result_sha256=sha(unit/'RESULT.json')))
                rows.append(proofs.unit(unit,{'root':n,'condition':condition,'identity':row['identity']}))
                files.extend([unit/'RESULT.json',unit/'CLOSED.json',unit/'PROVIDER_COMMITTED.json'])
        try:base_ready(proofs,roots,identity)
        except FileNotFoundError:pass
        else:raise AssertionError('Memory-only Base rows allowed training phase')
        proofs.seal('official_Base_common_stats',files,{'rows':rows})
        assert len(base_ready(proofs,roots,identity))==12
        checks.append('Base12 requires every CLOSED/provider proof and final durable phase receipt')
        file=files[0];before=file.read_bytes();file.write_bytes(before+b' ')
        try:base_ready(proofs,roots,identity)
        except ValueError:pass
        else:raise AssertionError('Changed Base file allowed phase transition')
        file.write_bytes(before)
        checks.append('Changed file bytes refuse phase advance')
        pending=root/'pending';pending.mkdir();write(pending/'result.json',{'synthetic':True})
        original=sha(pending/'result.json');provider.fail=True
        try:proofs.seal('pending',[pending/'result.json'],{'synthetic':True})
        except OSError:pass
        else:raise AssertionError('Storage fault accepted')
        assert not (pending/'COMMITTED.json').exists()
        provider.fail=False
        assert proofs.reconcile_phase('pending')=={'synthetic':True} and sha(pending/'result.json')==original
        checks.append('Closed phase storage retry publishes identical bytes without any compute callback')
        private=root/'.private';private.mkdir();write(private/'access.json',{'expires_at_epoch':time.time()+100})
        boundary=Boundary(root,{'closeout_reserve_seconds':200})
        assert boundary.reason()=='ACCESS_SAVE_BOUNDARY_NOT_VM_LEASE'
        write(private/'access.json',{'expires_at_epoch':time.time()+1000},replace=True)
        assert boundary.reason() is None
        (root/'STOP').write_text('synthetic test');assert boundary.reason()=='SCOPED_STOP'
        checks.append('Current renewed credential expiry observed; scoped STOP precedes new phase')
    value=dict(status='SYNTHETIC_PHASE_PROOFS_PASS',checks=checks,
        source_sha256={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')},
        actual_model_loads=0,actual_optimizer_updates=0,actual_native_calls=0,
        actual_provider_calls=0,cross_vm_compute_resume='NOT_QUALIFIED')
    with Path(a.output).open('x',encoding='utf8') as f:json.dump(value,f,indent=2)
    print(json.dumps(value))

if __name__=='__main__':main()
