"""CPU-only verification of the closed native qualification and source archive."""
import hashlib
import json
import zipfile
from pathlib import Path
import numpy as np
from research.skill_recovery import common
from .native_entry import from_arrays


def audit():
    root=common.ROOT;run=root/'.runtime/control_induced_native_20261015'
    contract=root/'plans/20261015_control_induced_transfer/NATIVE_CONTRACT.json'
    c=common.read_json(contract);result=common.read_json(run/'RESULT.json')
    ledger=common.read_json(run/'budget_ledger.json')
    assert result['status']=='PASS_OLD_STATE_PERSISTED_NATIVE_QUALIFICATION'
    assert result['contract_digest']==ledger['contract_digest']==c['digest']
    assert not common.owner_alive(run) and ledger['pending_query'] is None
    assert all(ledger[k]<=v for k,v in c['caps'].items())
    archive=root/'reports/control_induced_transfer_qualification_20261015/SOURCE_SNAPSHOT.zip'
    normalized={Path(p).as_posix():h for p,h in c['sources'].items()}
    with zipfile.ZipFile(archive) as z:
        for p,h in normalized.items():
            assert hashlib.sha256(z.read(p)).hexdigest()==h,p
    checks=[];queries=0
    for case in result['cases']:
        key=case['state_id'];entry=common.episode_unit(run,'persisted_entries',key)
        packet=from_arrays(entry[1]);row,a=common.episode_unit(run,'qualified_cases',key)
        assert row==case and packet['input_sha256']==row['input_sha256']
        assert case['gpu']['compute_device']=='cuda:0'
        assert 'NVIDIA' in case['gpu']['gl_vendor'] and '5060' in case['gpu']['compute_name']
        assert row['copy_and_persisted_continuations_bit_exact'] is True
        # Both continuation executions were compared before atomic submission.
        # Only the accepted arrays are stored, so this audit cannot independently
        # recreate the second execution without repeating GPU simulation.
        for model in row['models']:
            p=model+'__';action=a[p+'action_xy'];pred=a[p+'predicted_chunks']
            assert np.array_equal(action,pred.reshape(-1,2)[:len(action)])
            assert np.array_equal(a[p+'integration'][0],packet['integration'])
            assert np.array_equal(a[p+'replan_steps'],np.arange(packet['current_step'],packet['current_step']+len(action),6))
            for i,step in enumerate(a[p+'replan_steps']):
                q,v=common.episode_unit(run,'queries',key+'|'+model+'|'+str(step))
                assert q['endpoint_sha256']==c['endpoints'][model]['sha256']
                assert np.array_equal(v['prediction'],pred[i])
                assert np.array_equal(v['pre_integration'],a[p+'integration'][6*i])
                queries+=1
        checks.append({'state_id':key,'native_bytes':len(packet['native_data_bytes']),'gpu':case['gpu']})
    assert queries==ledger['queries']==8 and ledger['controls']==1602
    assert ledger['resets']==2 and ledger['restores']==8
    report={'status':'PASS_SAVED_NATIVE_QUALIFICATION_AUDIT','observed_utc':common.now_utc(),
            'contract_sha256':common.sha256_file(contract),'result_sha256':common.sha256_file(run/'RESULT.json'),
            'source_archive_sha256':common.sha256_file(archive),'archived_sources':len(normalized),
            'cases':checks,'budget':ledger,
            'scope':'Saved native bytes, inputs, arrays, queries, counters and archived sources verified. Live parity is the worker observation; no independent second simulation, deterministic fresh inference or process-level STOP/resume qualification claimed.'}
    out=root/'reports/control_induced_transfer_qualification_20261015/SAVED_AUDIT.json'
    common.write_json(out,report);return report


if __name__=='__main__':
    r=audit();print({k:r[k] for k in ('status','archived_sources','cases')})
