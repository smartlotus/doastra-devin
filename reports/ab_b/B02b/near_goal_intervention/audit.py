"""Recompute the six suffix outcomes from exact archived action/state records."""
from collections import Counter,deque
from datetime import datetime,timezone
from hashlib import sha256
import gzip
import io
import json
from pathlib import Path
import sys

import numpy as np

import operate as operator
from audit_fit import pinned_members
from qualify import fetch


def digest(array):
    return sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def trace_summary(body,case,arm,trial,bounds):
    records=list(map(json.loads,body.splitlines()))
    assert records[0]['kind']=='cut' and records[0]['step']==case['cut_control']
    assert records[0]['arm']==arm
    queue=deque();controls=[];queries=[];status=None;refused=False
    step=case['cut_control']
    for row in records[1:]:
        assert status is None
        if row['kind']=='query':
            assert row['step']==step and not queue and step%6==0
            block=np.asarray(row['raw'],np.float32)
            assert block.shape==(6,2) and np.isfinite(block).all() and digest(block)==row['raw_sha256']
            if not queries:
                expected=case['queries'][0 if arm=='ORIGINAL' else 1]
                assert row['raw_sha256']==expected['block_sha256']
            queue.extend(block);queries.append(row)
        elif row['kind'] in ('control','envelope_refusal'):
            assert queue and row['step']==step+1 and not refused
            action=np.asarray(row['action'],np.float32)
            assert np.array_equal(action,queue.popleft())
            lower,upper=map(np.asarray,bounds)
            inside=bool(np.all((action>=lower)&(action<=upper)))
            assert inside==(row['kind']=='control')
            if not inside:
                refused=True
                continue
            assert not controls or not (controls[-1]['success'] or controls[-1]['truncated'])
            assert np.isfinite(row['dxy_m']) and np.isfinite(row['yaw_deg'])
            assert row['success']==(row['dxy_m']<=.015 and abs(row['yaw_deg'])<=5)
            assert not row['truncated'] or row['step']==1000
            assert len(row['observation_sha256'])==len(row['integration_sha256'])==64
            controls.append(row);step+=1
        elif row['kind']=='terminal':
            status=row['status']
            expected='ACTION_OUT_OF_ENVELOPE' if refused else (
                'SUCCESS' if controls and controls[-1]['success'] else
                'TIMEOUT' if controls and controls[-1]['truncated'] else None)
            assert status==expected and row['absolute_step']==step
        else:
            raise AssertionError('unexpected intervention trace record')
    assert status==trial['status'] and len(controls)==trial['controls'] and len(queries)==trial['policy_chunks']
    assert trial['absolute_terminal_control']==step
    if controls:
        assert controls[-1]['dxy_m']==trial['native_dxy_m'] and controls[-1]['yaw_deg']==trial['native_yaw_deg']
    position=[row['step'] for row in controls if row['dxy_m']<=.015]
    orientation=[row['step'] for row in controls if abs(row['yaw_deg'])<=5.]
    return dict(status=status,controls=len(controls),queries=len(queries),absolute_terminal_control=step,
                first_suffix_position_step=position[0] if position else None,
                position_band_samples=len(position),first_suffix_yaw_step=orientation[0] if orientation else None,
                first_suffix_position_exit_step=next((row['step'] for row in controls
                    if position and row['step']>position[0] and row['dxy_m']>.015),None),
                final_distance_mm=1000*trial['native_dxy_m'] if controls else None,
                final_yaw_error_deg=abs(trial['native_yaw_deg']) if controls else None),records


def main():
    base=operator.base;spec=operator.load();folder=operator.WORK/'shard_01'
    accepted=base.read(folder/'ARCHIVE_ACCEPTANCE.json')
    compact_path=folder/'drive_relay/AB_B_B02A_RESULT.json'
    compact=base.read(compact_path);saved=base.read(folder/'SAVE_RESPONSE.json')
    assert accepted['contract_id']==compact['contract_id']==spec['contract_id']
    assert accepted['compact_result']==base.proof(compact_path) and accepted['provider_readback']=='FULL_BYTE_SHA256_PASS'
    assert (accepted['compute']['ref'],accepted['compute']['kernel_id'],accepted['compute']['version'],
            accepted['compute']['provider_status'])==(operator.REF,saved['kernelId'],saved['versionNumber'],'COMPLETE')
    assert compact['status']=='COMPLETE' and compact['failure'] is compact['pending'] is None
    sys.path.append(str(operator.ROOT/'.runtime/kaggle_adapter_20261024/venv/Lib/site-packages'))
    archive_pin={key:accepted['uploaded'][key] for key in ('bytes','sha256')}
    raw=fetch(dict(compute=accepted['compute'],archive=archive_pin),spec['shards'][0]['archive_cap_bytes'])
    members=pinned_members(raw,compact['archive']['members'])
    assert json.loads(members['TERMINAL.json'])=={k:v for k,v in compact.items() if k!='archive'}
    detail=json.loads(members['SHARD_RESULT.json'])
    assert detail['trials']==compact['trials'] and len(detail['trials'])==6
    ledger=json.loads(members['LEDGER.json']);counts=compact['counts']
    assert counts==detail['counts']==ledger['counts'] and ledger['pending'] is None
    assert ledger['contract_id']==spec['contract_id'] and set(counts)==set(spec['limits'])
    assert all(type(value) is int and 0<=value<=spec['limits'][key] for key,value in counts.items())
    assert counts['teacher_queries']==counts['teacher_nfe']==counts['optimizer_updates']==counts['resets']==0
    assert counts['restores']==6 and counts['physics_steps']==50*counts['controls']
    checked=[];sources={};total=Counter()
    for case in spec['cases']:
        rows=[]
        for arm in ('ORIGINAL','SIBLING_BLOCK'):
            tag=case['id']+'_'+arm
            trial,=[row for row in compact['trials'] if row['id']==tag and row['case']==case['id'] and row['arm']==arm]
            raw_trace=gzip.decompress(members[tag+'_TRACE.jsonl.gz'])
            summary,trace=trace_summary(raw_trace,case,arm,trial,spec['action_bounds_m'])
            total.update(controls=summary['controls'],queries=summary['queries'])
            comparisons=members[tag+'_ORIGINAL_COMPARISONS.jsonl']
            if arm=='ORIGINAL':
                source=case['source'];key=source['archive']['sha256']
                if key not in sources:
                    blob=fetch(source)
                    stage=operator.parent.prior.FORMAL/f"shard_{2 if case['failing_endpoint']==1 else 4:02d}"
                    source_compact=base.read(stage/'drive_relay/AB_B_B02A_RESULT.json')
                    sources[key]=pinned_members(blob,source_compact['archive']['members'])
                original=gzip.decompress(sources[key][source['trace']['path']])
                assert sha256(original).hexdigest()==source['raw_trace']['sha256']
                original=list(map(json.loads,original.splitlines()))
                states={row['step']:row for row in original if row['kind']=='control'}
                queries={row['step']:row for row in original if row['kind']=='query'}
                proof_rows=list(map(json.loads,comparisons.splitlines()))
                controls=[row for row in trace if row['kind']=='control']
                assert len(proof_rows)==len(controls)==1000-case['cut_control']
                assert summary['status']=='TIMEOUT'
                for control,proof in zip(controls,proof_rows,strict=True):
                    expected=states[control['step']]
                    assert proof['expected']==expected and proof['observed']==control and all(proof['exact_fields'].values())
                    exact=('kind','step','action','success','truncated','observation_sha256','integration_sha256')
                    assert all(control[k]==expected[k] for k in exact)
                    assert abs(control['dxy_m']-expected['dxy_m'])<=1e-12 and abs(control['yaw_deg']-expected['yaw_deg'])<=1e-10
                for query in (row for row in trace if row['kind']=='query'):
                    assert query['raw_sha256']==queries[query['step']]['raw_sha256']
            else:
                assert not comparisons
            assert trace[0]['history_sha256']==states[case['cut_control']]['observation_sha256']
            assert trace[0]['integration_sha256']==states[case['cut_control']]['integration_sha256']
            rows.append(dict(arm=arm,**summary))
        checked.append(dict(case=case['id'],cut_control=case['cut_control'],rows=rows))
    assert counts['controls']==total['controls'] and counts['native_policy_queries']==total['queries']+3
    assert counts['fte_queries']==counts['native_policy_queries']+12
    successes=sum(row['rows'][1]['status']=='SUCCESS' for row in checked)
    decision='LOCAL_SIBLING_BLOCK_EFFECT' if successes else 'CLOSE_ONE_SIBLING_BLOCK_RECIPE'
    assert compact['sibling_successes']==successes and compact['decision']==decision
    result=dict(status='SIBLING_BLOCK_ALL_THREE_PAIRS_VERIFIED',decision=decision,
                observed_utc=datetime.now(timezone.utc).isoformat(),contract_id=spec['contract_id'],
                compute=accepted['compute'],archive=accepted['uploaded'],counts=counts,
                active_seconds=compact['elapsed_seconds'],cases=checked,opened_development_only=True)
    base.write(operator.HERE/'AUDIT_001.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
