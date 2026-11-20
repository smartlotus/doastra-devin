"""Saved provenance/counter audit; no native model or controller construction."""
from pathlib import Path
import math
import numpy as np
from research.skill_recovery import common
from . import geometry


def require(value,message):
    if not value:raise ValueError(message)


def audit(run,c,budget):
    run=Path(run);used=budget['used'];trials={}
    require(budget['contract_digest']==c['digest'] and budget['caps']==c['caps'],'ledger identity')
    require(budget['pending_trial'] is None,'unresolved pending trial')
    for name,cap in c['caps'].items():require(0<=used[name]<=cap,'work cap: '+name)
    for key,caps in c['case_caps'].items():
        for name,cap in caps.items():require(0<=budget['case_used'][key].get(name,0)<=cap,'case work cap')
    expected=dict(trial_controls=0,trial_substeps=0,trial_copies=0,qualification_controls=0,candidate_attempts=0)
    for key,n in budget['trial_attempts'].items():
        require(1<=n<=2,'trial retry limit');spec=budget['trial_specs'][key];length=spec['length']
        expected['trial_controls']+=length*n;expected['trial_substeps']+=50*length*n;expected['trial_copies']+=n
        expected['qualification_controls' if spec['qualification'] else 'candidate_attempts']+=(length if spec['qualification'] else 1)*n
    for name,n in expected.items():require(used[name]==n,'trial reservations do not reconcile: '+name)
    require(len(budget['sweeps_reserved'])==len(set(budget['sweeps_reserved']))==used['planning_sweeps'],'planning reservations')
    require(used['live_substeps']==50*used['live_controls'],'live substep reservations')
    actual_controls=actual_substeps=0
    for p in (run/'units/trials').glob('*.json'):
        key=common.read_json(p)['key'];row,a=common.episode_unit(run,'trials',key)
        require(row['contract_digest']==c['digest'],'foreign trial')
        require(row['case_key'] in c['case_caps'] and row['path_sha256']==geometry.path_hash(a['action_xy']),'trial path identity')
        require(a['action_xy'].dtype==np.float32 and a['action_xy'].shape==(row['reserved_controls'],2),'trial command shape')
        require(0<=row['completed_controls']<=row['reserved_controls'] and 0<=row['completed_substeps']<=row['reserved_substeps'],'actual trial work')
        if row['status']=='COMPLETE':
            require(row['completed_controls']==len(a['action_xy'])==row['finite_trace_controls'],'complete trial action count')
            require(row['completed_substeps']==50*len(a['action_xy']),'complete trial substep count')
            require(np.array_equal(a['finite_executed_actions'],a['action_xy']),'complete trial commands')
            require(len(a['integration'])==len(a['action_xy'])+1 and all(np.isfinite(v).all() for v in a.values()),'complete trial arrays')
            final={n:a[n][-1] for n in ('block_xy','block_yaw','block_z')}
            require(row['cost']==geometry.score(final,a['target_xy'][0],a['target_yaw'][0],len(a['action_xy'])),'trial ranking objective')
        else:require(row['status']=='INVALID_TRIAL' and row['cost'] is None,'invalid candidate counted as finite')
        actual_controls+=row['completed_controls'];actual_substeps+=row['completed_substeps'];trials[key]=(row,a)
    require(actual_controls==budget['actual_trial_controls'] and actual_substeps==budget['actual_trial_substeps'],'committed actual trial totals')
    require(sum(x['reserved_controls'] for x in budget['unknown_events'])==budget['unknown_trial_reserved_controls'],'unknown charged work')
    require(len(budget['accounted_trials'])==sum(budget['trial_attempts'].values()),'unaccounted trial attempt')
    rows=[];live_total=0;selected=set()
    for case in c['cases']:
        row,a=common.episode_unit(run,'cases',case['key'])
        require(row['contract_digest']==c['digest'] and row['case_key']==case['key'],'case identity')
        if not row['native_entry_verified']:
            require(row['outcome']=='INCOMPLETE_RESOURCE_OR_PLANNING_CAP' and row['controls']==0 and row['last_step'] is None and not a,'unstarted case cannot be success/failure')
            rows.append(row);continue
        count=len(a['action_xy']);cut=case['cut_step']
        require(a['action_xy'].shape==(count,2) and a['action_xy'].dtype==np.float32,'live command shape/dtype')
        require(all(np.isfinite(v).all() for n,v in a.items() if n!='trial_key'),'nonfinite live trace')
        require(row['controls']==count and row['last_step']==cut+count<=1000,'live horizon')
        require(len(a['integration'])==count+1 and np.isfinite(a['integration']).all(),'live integration trace')
        require(len(a['trial_key'])==len(a['trial_lane'])==count,'live provenance cursor count')
        _,entry=common.episode_unit(common.ROOT/c['source_run'],'cuts',case['key'])
        require(np.array_equal(a['integration'][0],entry['integration']),'same native initial state')
        distance=np.linalg.norm(a['block_xy']-a['target_xy'],axis=1)
        require(np.allclose(distance,a['dxy'],atol=1e-12,rtol=0),'physical distance inconsistency')
        require(np.array_equal(a['mocap_xy'][1:].astype(np.float32),a['action_xy']),'actual live targets')
        hits=np.flatnonzero((distance<=.015)&(a['yaw_error_deg']<=5.))
        success=row['outcome']=='FIRST_JOINT_SUCCESS_WITNESSED'
        require(hits.tolist()==([count] if success else []),'first simultaneous success')
        require(row['first_success_absolute_step']==(cut+count if success else None),'success step receipt')
        if row['outcome']=='COMPLETE_HORIZON_NO_SUCCESS':require(cut+count==1000,'partial case is not full-horizon failure')
        require(row['outcome'] in ('FIRST_JOINT_SUCCESS_WITNESSED','COMPLETE_HORIZON_NO_SUCCESS','INCOMPLETE_RESOURCE_OR_PLANNING_CAP'),'unknown case outcome')
        if row['trial_qualification_passed']:
            proof=common.episode_unit(run,'qualification',case['key'])
            require(proof is not None and proof[0]['status']=='PASS_NATIVE_TRIAL_VS_ARCHIVED_CONTROL'
                and proof[0]['contract_digest']==c['digest'] and proof[0]['case_key']==case['key'],'qualification missing/foreign')
            q,z=trials['qualification|'+case['key']]
            source=common.episode_unit(common.ROOT/c['source_run'],'sources',case['key'])[1]
            require(np.array_equal(z['action_xy'],source['action_xy'][cut:cut+6]),'qualification actions')
            require(np.allclose(z['integration'],source['integration'][cut:cut+7],atol=c['parity_atol'],rtol=0),'qualification physical parity')
        if count:require(row['trial_qualification_passed'],'live work before qualification')
        for i,(key,lane) in enumerate(zip(a['trial_key'],a['trial_lane'])):
            key=str(key);lane=int(lane);q,z=trials[key]
            require(q['status']=='COMPLETE' and q['case_key']==case['key'] and q['step']+lane==cut+i,'selected trial identity/cursor')
            require(np.array_equal(z['action_xy'][lane],a['action_xy'][i]),'selected raw live target')
            require(np.allclose(z['integration'][lane:lane+2],a['integration'][i:i+2],atol=c['parity_atol'],rtol=0),'selected trial/live parity')
            if key not in selected:
                prefix,idx=key.rsplit('|',1);best=None
                for candidate in range(48):
                    other=trials.get(prefix+'|'+str(candidate));require(other is not None,'selection before all fixed candidates completed')
                    rr,_=other
                    if rr['status']=='COMPLETE':
                        value=(rr['cost'],candidate)
                        if best is None or value<best:best=value
                require(best is not None and best[1]==int(idx),'selected path not original first minimum-cost candidate')
                selected.add(key)
        live_total+=count;rows.append(row)
    require(live_total<=used['live_controls'],'unaccounted committed live controls')
    return dict(status='PASS_SAVED_PRIVILEGED_REFERENCE_AUDIT',rows=rows,
        committed_live_controls=live_total,charged_live_control_attempts=used['live_controls'],
        charged_trial_control_reservations=used['trial_controls'],committed_actual_trial_controls=actual_controls,
        committed_actual_trial_substeps=actual_substeps,unknown_trial_reserved_controls=budget['unknown_trial_reserved_controls'],
        complete_or_invalid_trial_receipts=len(trials),selected_primitive_paths=len(selected),
        scope='Saved numerical/provenance/counter audit, not independent physics replication, student learning, qualified demonstrations or novelty.')
