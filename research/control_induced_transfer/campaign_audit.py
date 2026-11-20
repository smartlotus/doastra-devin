"""Saved-array trajectory audit independent of the control loop."""
import numpy as np
from research.skill_recovery import common
from .protocol import first_entry
from .campaign import PURPOSES,SEEDS,source_key,selected,reading
from research.rotation_reference.runner import arrays_digest
from research.perception_lifecycle.probe import camera_stats
from .native_entry import from_arrays


def trajectory(run,stage,key,c):
    row,a=common.episode_unit(run,stage,key);n=row['controls'];start=row['start_step']
    assert row['contract_digest']==c['digest'] and row['valid'] is True
    assert row['last_step']==start+n<=1000 and a['action_xy'].shape==(n,2)
    assert a['integration'].shape[0]==n+1
    assert all(np.isfinite(v).all() for v in a.values())
    hits=np.flatnonzero((a['dxy']<=.015)&(a['yaw_error_deg']<=5)).tolist()
    assert hits==([n] if row['success'] else [])
    assert row['success'] or row['last_step']==1000
    assert row['endpoint_sha256']==c['endpoints'][row['model']]['sha256']
    assert row['gpu']['compute_device']=='cuda:0' and 'NVIDIA' in row['gpu']['gl_vendor']
    assert a['replan_steps'].tolist()==list(range(start,start+n,6))
    assert len(a['predicted_chunks'])==(n+5)//6==row['query_count']
    assert np.array_equal(a['action_xy'],a['predicted_chunks'].reshape(-1,2)[:n])
    for i,step in enumerate(a['replan_steps']):
        q,z=common.episode_unit(run,'queries',('candidate|' if stage=='candidates' else '')+key+'|'+str(step))
        assert q['endpoint_sha256']==row['endpoint_sha256'] and q['step']==int(step)
        assert q['contract_digest']==c['digest']
        raw={k:z[k] for k in ('cam_top','cam_side','joint_state')}
        assert arrays_digest(raw)==q['input_sha256']
        cameras=[{name:camera_stats(z[name][j],c['camera_health']) for name in ('cam_top','cam_side')} for j in range(2)]
        assert cameras==q['camera_receipts'] and all(s['healthy'] for f in cameras for s in f.values())
        assert np.array_equal(z['prediction'],a['predicted_chunks'][i])
        assert np.array_equal(z['pre_integration'],a['integration'][6*i])
    if stage=='sources':
        entry=first_entry(a['block_xy'],a['dxy'],a['yaw_error_deg'],purpose=row['purpose'])
        assert row['cut_step']==(entry['step'] if entry else None)
        if entry:
            cut,z=common.episode_unit(run,'cuts',key)
            assert all(cut[k]==v for k,v in entry.items())
            assert np.array_equal(z['integration'],a['integration'][entry['step']])
    else:
        source,sa=common.episode_unit(run,'sources',key);cut,z=common.episode_unit(run,'cuts',key)
        packet=from_arrays(z)
        assert row['entry_input_sha256']==packet['input_sha256']
        assert row['start_step']==source['cut_step']==cut['step']
        assert np.array_equal(a['integration'][0],sa['integration'][row['start_step']])
    return row


def audit(run,c,seal):
    for path,h in seal['source_files'].items():assert common.sha256_file(run/path)==h
    count={'sources':0,'candidates':0};controls=queries=cuts=0;roots={}
    for seed in SEEDS:
        for purpose in PURPOSES:
            expected=selected(run,c,seed,purpose)
            assert seal['pools'][str(seed)][purpose]==expected
            for root in c['root_ids'][purpose]:
                key=source_key(seed,purpose,root)
                if common.episode_unit(run,'sources',key) is None:continue
                r=trajectory(run,'sources',key,c);count['sources']+=1;controls+=r['controls'];queries+=r['query_count']
                previous=roots.setdefault(root,r['initial_state_sha256'])
                assert previous==r['initial_state_sha256'],'same root different initial physical state across seeds'
                cuts+=int(r['cut_step'] is not None)
            for item in expected:
                r=trajectory(run,'candidates',item['key'],c);count['candidates']+=1;controls+=r['controls'];queries+=r['query_count']
    ledger=common.read_json(run/'budget_ledger.json')
    assert ledger['contract_digest']==c['digest'] and ledger['pending_query'] is None
    assert all(ledger[k]<=v for k,v in c['caps'].items())
    assert ledger['controls']>=controls and ledger['queries']>=queries
    assert ledger['resets']>=count['sources'] and ledger['restores']>=count['candidates']
    return {'status':'PASS_SAVED_CONDITIONAL_TRANSFER_AUDIT','observed_utc':common.now_utc(),
            'units':count,'cut_count':cuts,'committed_controls':controls,'committed_queries':queries,
            'actual_budget':ledger,'reading':reading(run,c,seal),
            'scope':'Saved units, physical entries, first task success, first trigger, sealed selection, action/query provenance and charged caps; no global historical disjointness or fresh simulator replay.'}
