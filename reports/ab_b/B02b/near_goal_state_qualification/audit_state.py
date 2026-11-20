"""Verify all reconstructed source rows and snapshots from the accepted archive."""
from datetime import datetime,timezone
from hashlib import sha256
import argparse
import gzip
import io
import json
import sys

import numpy as np

import operate_state as operator
from audit_fit import pinned_members
from qualify import fetch


def digest(array):
    return sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def main():
    base=operator.base
    spec=operator.load()
    path=operator.WORK/'shard_01'
    accepted=base.read(path/'ARCHIVE_ACCEPTANCE.json')
    compact_path=path/'drive_relay/AB_B_B02A_RESULT.json'
    compact=base.read(compact_path)
    saved=base.read(path/'SAVE_RESPONSE.json')
    assert compact['contract_id']==accepted['contract_id']==spec['contract_id']
    assert accepted['compact_result']==base.proof(compact_path) and accepted['provider_readback']=='FULL_BYTE_SHA256_PASS'
    assert (accepted['compute']['ref'],accepted['compute']['kernel_id'],accepted['compute']['version'],
            accepted['compute']['provider_status'])==(operator.REF,saved['kernelId'],saved['versionNumber'],'COMPLETE')
    assert compact['status']=='NEAR_GOAL_STATE_QUALIFICATION_PASS' and compact['failure'] is compact['pending'] is None
    assert compact['counts']==spec['limits'] and compact['elapsed_seconds']<spec['shards'][0]['active_seconds']
    sys.path.append(str(operator.ROOT/'.runtime/kaggle_adapter_20261024/venv/Lib/site-packages'))
    pin={key:accepted['uploaded'][key] for key in ('bytes','sha256')}
    assert pin=={key:compact['archive'][key] for key in pin}
    raw=fetch(dict(compute=accepted['compute'],archive=pin),spec['shards'][0]['archive_cap_bytes'])
    members=pinned_members(raw,compact['archive']['members'])
    assert json.loads(members['TERMINAL.json'])=={k:v for k,v in compact.items() if k!='archive'}
    detail=json.loads(members['SHARD_RESULT.json'])
    assert detail['cases']==compact['cases'] and detail['counts']==compact['counts']
    ledger=json.loads(members['LEDGER.json'])
    assert ledger['contract_id']==spec['contract_id'] and ledger['counts']==compact['counts'] and ledger['pending'] is None
    source_members={}
    checked=[]
    for case,row in zip(spec['cases'],compact['cases'],strict=True):
        assert case['id']==row['id'] and case['cut_control']==row['cut_control']
        source=case['source'];source_hash=source['archive']['sha256']
        if source_hash not in source_members:
            source_raw=fetch(source)
            root=operator.prior.FORMAL/f"shard_{2 if case['failing_endpoint']==1 else 4:02d}"
            source_compact=base.read(root/'drive_relay/AB_B_B02A_RESULT.json')
            source_audit=base.read(root/'NATIVE_AUDIT.json')
            assert base.proof(root/'NATIVE_AUDIT.json')==source['source_audit']
            assert source_audit['contract_id']==source_compact['contract_id'] and source_audit['compute']==source['compute']
            source_members[source_hash]=pinned_members(source_raw,source_compact['archive']['members'])
        archive=source_members[source_hash]
        trace_raw=gzip.decompress(archive[source['trace']['path']])
        assert len(trace_raw)==source['raw_trace']['bytes'] and sha256(trace_raw).hexdigest()==source['raw_trace']['sha256']
        trace=list(map(json.loads,trace_raw.splitlines()))
        states=[x for x in trace if x['kind'] in ('reset','control')][:case['cut_control']+1]
        query,=[x for x in trace if x['kind']=='query' and x['step']==case['cut_control']]
        log=list(map(json.loads,members[case['id']+'_REPLAY.jsonl'].splitlines()))
        assert len(states)==len(log)==case['cut_control']+1
        maximum={'dxy_m':0.,'yaw_deg':0.}
        for step,(state,record) in enumerate(zip(states,log,strict=True)):
            assert record['step']==step and record['expected']==state
            observed=record['observed']
            required={'kind','step','observation_sha256','integration_sha256','dxy_m','yaw_deg'}
            required|={'physical_root_sha256','initially_successful'} if step==0 else {'action','success','truncated'}
            assert required<=set(state) and required<=set(observed)
            fields=required-{'dxy_m','yaw_deg'}
            assert record['exact_fields']=={key:True for key in fields}
            assert all(type(observed[key]) is type(state[key]) and observed[key]==state[key] for key in fields)
            for key,epsilon in (('dxy_m',1e-12),('yaw_deg',1e-10)):
                difference=abs(observed[key]-state[key])
                assert np.isfinite(difference) and difference<=epsilon and record['scalar_abs_errors'][key]==difference
                maximum[key]=max(maximum[key],difference)
        snapshot=row['snapshot'];body=members[snapshot['path']]
        assert len(body)==snapshot['bytes'] and sha256(body).hexdigest()==snapshot['sha256']
        with np.load(io.BytesIO(body),allow_pickle=False) as packet:
            metadata=json.loads(packet['metadata'].item())
            assert metadata['binding']==dict(contract_id=spec['contract_id'],case=case['id'],source=source['compute'])
            assert metadata['step']==case['cut_control'] and metadata['horizon']==1000
            assert metadata['native_sha256']==sha256(packet['mjdata'].tobytes()).hexdigest()
            assert digest(packet['integration'])==states[-1]['integration_sha256']==row['integration_sha256']
            assert packet['pending'].shape==(0,2) and packet['pending'].dtype==np.float32
            frame_digests=[]
            for index in (0,1):
                h=sha256()
                for camera in ('cam_top','cam_side'):
                    image=packet[camera][index];assert image.shape==(224,224,3) and image.dtype==np.uint8
                    h.update(image.tobytes())
                assert packet['joints'].shape==(2,5) and packet['joints'].dtype==np.float64
                h.update(packet['joints'][index].astype('<f8').tobytes());frame_digests.append(h.digest())
            h=sha256(b'ab-b-so100-history-v1\0')
            h.update(f"{case['cut_control']-1},{case['cut_control']}\0".encode('ascii'))
            for frame in frame_digests:h.update(frame)
            assert h.hexdigest()==metadata['input_sha256']==states[-1]['observation_sha256']==row['history_sha256']
        original,sibling=row['queries']
        assert original['role']=='original' and sibling['role']=='sibling'
        for item,index in zip((original,sibling),(case['failing_endpoint'],case['sibling_endpoint']),strict=True):
            expected=spec['endpoints'][index]
            block=np.asarray(item['block_m'],np.float32)
            assert item['endpoint_id']==f"{expected['arm']}_{expected['seed']}" and item['head_checkpoint']==expected['checkpoint']
            assert block.shape==(6,2) and np.isfinite(block).all() and digest(block)==item['block_sha256']
        assert original['block_sha256']==query['raw_sha256']==query['served_sha256']
        assert np.array_equal(np.asarray(original['block_m'],np.float32),np.asarray(query['raw'],np.float32))
        difference=float(np.linalg.norm(np.asarray(original['block_m'])-np.asarray(sibling['block_m']),axis=1).mean()*1000)
        assert abs(difference-row['model_difference_mm'])<1e-9
        assert abs(row['native_distance_error_m']-states[-1]['dxy_m'])<=1e-12
        assert abs(row['native_yaw_error_deg']-states[-1]['yaw_deg'])<=1e-10
        checked.append(dict(id=case['id'],cut_control=case['cut_control'],snapshot=snapshot,
                            history_sha256=row['history_sha256'],integration_sha256=row['integration_sha256'],
                            maximum_scalar_residuals=maximum,mean_block_difference_mm=row['model_difference_mm']))
    assert len(checked)==3
    report=dict(status='NEAR_GOAL_REPLAY_RESTORE_AND_QUERY_VERIFIED',observed_utc=datetime.now(timezone.utc).isoformat(),
                contract_id=spec['contract_id'],compute=accepted['compute'],archive=accepted['uploaded'],
                compact=accepted['compact_result'],counts=compact['counts'],active_seconds=compact['elapsed_seconds'],
                cases=checked,native_runtime_restore_scope='Same-process saved NPZ reload and restore with fresh rendering',
                zero_new_audit_controls=True,zero_new_audit_model_calls=True)
    base.write(operator.HERE/'QUALIFICATION_AUDIT_001.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--revision',type=int,choices=(1,2),default=2)
    args=p.parse_args()
    operator.WORK=operator.WORK_FIRST if args.revision==1 else operator.WORK_SECOND
    operator.REF=f'lotus30/doastra-ab-b-neargoal-qual-20261116-{args.revision:03d}'
    main()
