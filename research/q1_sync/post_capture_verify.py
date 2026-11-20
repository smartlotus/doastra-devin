"""Versioned CPU re-audit: honor pinned keyframe time; frozen verifier and native raw evidence remain unchanged."""
from pathlib import Path
import importlib.util
import time
import numpy as np
from .common import REPORT,RUN,load_contract,ROOT,PHASES,JOINTS,OFFSETS,read,sha,digest,array_sha,contained,predicate,write

def verify(run,contract,write_result=False):
    start=time.monotonic();run=Path(run);c=contract
    if any((run/n).exists() for n in ['DEADLINE.json','ERROR.json','owner.json']):raise ValueError('Incomplete/error/live owner cannot be qualified')
    m=read(run/'Q1_RAW_MANIFEST.json');b=read(run/'BUDGET.json')
    if m.get('evidence_origin')=='NATIVE_Q1_CAPTURE':
        supervisor=read(ROOT/'.runtime/q1_sync_diagnostic_20261019_v1/SUPERVISION.json')
        owner=m['worker_identity']
        if supervisor['expired'] or supervisor['exit_code']!=0 or supervisor['contract_digest']!=c['digest'] or supervisor['pid']!=owner['pid'] or supervisor['created']!=owner['created']:raise ValueError('Native process termination/identity not qualified')
    if m['contract_digest']!=c['digest'] or b['contract_digest']!=c['digest'] or b['status']!='CAPTURE_COMPLETE':raise ValueError('Terminal identity differs')
    if m['mask']!=8191 or m['mujoco_version']!='3.3.7' or m['plugin_count']!=0 or not m['callbacks'] or not all(m['callbacks'].values()):raise ValueError('Native metadata qualification')
    for p,h in c['inputs_sha256'].items():
        if sha(p)!=h:raise ValueError('Contract source/input drift')
    for n,h in m['files_sha256'].items():
        if sha(contained(run,n))!=h:raise ValueError('Raw file hash differs: '+n)
    for p,h in m['source_sha256'].items():
        if sha(p)!=h:raise ValueError('Worker/verifier source drift')
    if sha(run/'compiled_model.bin')!=m['compiled_model_sha256']:raise ValueError('Compiled model identity')
    events=read(run/'events.json');frames=read(run/'frames.json');checks=read(run/'checkpoints.json');ops=read(run/'operations.json')
    if len(events)!=84 or len(frames)!=56 or len(checks)!=14:raise ValueError('Incomplete14x6/four-view membership')
    arrays=np.load(run/'snapshots.npz',allow_pickle=False)
    used=set()
    def a(ref):
        v=arrays[ref['key']];used.add(ref['key'])
        if list(v.shape)!=ref['shape'] or v.dtype.str!=ref['dtype'] or not np.isfinite(v).all() or array_sha(v)!=ref['sha256']:raise ValueError('Raw array identity')
        return v
    mapping=m['mapping'];qadr=mapping['qpos_addresses'];jids=mapping['joint_ids'];aids=mapping['actuator_ids']
    if mapping['joint_names']!=list(JOINTS) or len(set(qadr))!=5 or len(set(jids))!=5 or len(set(aids))!=5:raise ValueError('Named hinge identity')
    mm={k:a(v) for k,v in m['model_arrays'].items()}
    pool=mm['names'].tobytes()
    def name(kind,i):
        offset=int(mm['name_'+kind+'adr'][i]);return pool[offset:pool.index(b'\0',offset)].decode('utf8')
    if [name('jnt',i) for i in jids]!=list(JOINTS) or [name('actuator',i) for i in aids]!=list(JOINTS):raise ValueError('Raw compiled names disagree')
    if [name('body',i) for i in mapping['body_ids']]!=['Fixed_Jaw','T_block','T_sign']:raise ValueError('Raw body reference names disagree')
    if [name('site',i) for i in mapping['site_ids']]!=['T_sign_anchor','T_block_anchor']:raise ValueError('Raw site reference names disagree')
    if mm['jnt_qposadr'][jids].tolist()!=qadr or mm['actuator_trnid'][aids,0].tolist()!=jids or qadr!=aids:raise ValueError('Compiled mapping differs')
    if mm['site_bodyid'][mapping['site_ids']].tolist()!=mapping['site_body_ids']:raise ValueError('Predicate site/body identity')
    if name('body',mapping['mocap_body_id'])!='target_mocap' or int(mm['body_mocapid'][mapping['mocap_body_id']])!=mapping['mocap_id']:raise ValueError('Compiled mocap identity')
    spec=importlib.util.spec_from_file_location('q1_cpu_fk',ROOT/'reports/20261019_l1_route_decision/observed_fk.py')
    fkmod=importlib.util.module_from_spec(spec);spec.loader.exec_module(fkmod);fk=fkmod.ObservedFK(c['robot_xml'])
    import xml.etree.ElementTree as ET
    keys=ET.parse(c['scene']).getroot().findall('./keyframe/key')
    if not keys:raise ValueError('Pinned keyframe0 missing')
    reset_time=float(keys[0].get('time','0'))
    def expected_time(index):
        value=reset_time
        for _ in range(index*c['substeps']):value+=c['timestep']
        return value
    maximum_raw=0.;maximum_can=0.;paired={};rngs={};raw_success=[];canonical_success=[];phase_rows=[];observer_changes=[];snapshots={}
    last_end=0
    for ordinal,e in enumerate(events):
        branch=ordinal//42;within=ordinal%42;idx=within//6;phase=PHASES[within%6];arm=['U','S'][branch]
        if (e['ordinal'],e['arm'],e['index'],e['phase'])!=(ordinal,arm,idx,phase):raise ValueError('Phase chronology/membership differs')
        if not last_end<=e['start_ns']<=e['end_ns']:raise ValueError('Host event order')
        last_end=e['end_ns']
        if e['branch_physics']!=idx*50 or e['total_physics']!=(branch*6+idx)*50:raise ValueError('Actual physics chronology')
        if abs(e['sim_time']-expected_time(idx))>1e-12:raise ValueError('Simulation time differs from recorded control count')
        if digest(e['rng_state'])!=e['rng_sha256'] or e['model_sha256']!=m['compiled_model_sha256'] or e['callbacks']!=m['callbacks']:raise ValueError('RNG/model/callback identity')
        v={k:a(ref) for k,ref in e['arrays'].items()}
        snapshots[arm,idx,phase]=v
        live=v['live_integration'];observed=v['observation_integration'];key=(arm,idx)
        if live.shape!=(m['state_size'],) or live.dtype!=np.float64 or not np.array_equal(live,observed):raise ValueError('Full integration/observation mismatch')
        if key in paired and not np.array_equal(live,paired[key]):raise ValueError('Observation changes integration')
        if key in rngs and e['rng_sha256']!=rngs[key]:raise ValueError('Observation changes RNG')
        paired[key]=live.copy();rngs[key]=e['rng_sha256']
        # Verify integration offsets from the pinned full-state layout: TIME then QPOS,QVEL.
        nq=len(v['qpos']);nv=len(v['qvel'])
        if not np.array_equal(live[1:1+nq],v['qpos']) or not np.array_equal(live[1+nq:1+nq+nv],v['qvel']):raise ValueError('qpos/qvel not in corresponding integration state')
        ordered=['time_state','qpos','qvel','act','qacc_warmstart','ctrl','qfrc_applied','xfrc_applied','eq_active','mocap_pos','mocap_quat','userdata','plugin_state']
        if v['time_state'].shape!=(1,) or float(v['time_state'][0])!=e['sim_time']:raise ValueError('Recorded simulation time differs from raw TIME')
        reconstructed=np.concatenate([v[n].ravel() for n in ordered])
        if not np.array_equal(live,reconstructed):raise ValueError('Full state component reconstruction differs')
        if not np.array_equal(v['qpos'][qadr],v['joints']):raise ValueError('Named current joint observation mismatch')
        xy=fk(v['joints'][None,:])[0]
        raw=float(np.linalg.norm(xy-v['raw_ee'][:2]));can=float(np.linalg.norm(xy-v['canonical_ee'][:2]))
        if not np.array_equal(v['raw_body_xy'][0],v['raw_ee'][:2]) or not np.array_equal(v['canonical_body_xy'][0],v['canonical_ee'][:2]):raise ValueError('FK body reference identity differs')
        maximum_raw=max(maximum_raw,raw);maximum_can=max(maximum_can,can)
        if phase=='truth':
            raw_success.append(predicate(v['raw_site_xy'],v['raw_predicate_xmat'])['success']);canonical_success.append(predicate(v['canonical_site_xy'],v['canonical_predicate_xmat'])['success'])
        phase_rows.append(dict(arm=arm,index=idx,phase=phase,raw_fk_error_m=raw,canonical_fk_error_m=can))
        if phase!='pre_render':
            baseline=snapshots[arm,idx,'pre_render']
            changed=[n for n in ['raw_ee','canonical_ee','raw_body_xy','canonical_body_xy','raw_body_xmat','canonical_body_xmat','raw_site_xy','canonical_site_xy'] if not np.array_equal(v[n],baseline[n])]
            if changed:observer_changes.append(dict(arm=arm,index=idx,phase=phase,changed_fields=changed))
    for idx in range(7):
        if not np.array_equal(paired['U',idx],paired['S',idx]) or rngs['U',idx]!=rngs['S',idx]:raise ValueError('U/S transition/RNG differs')
    for arm in ['U','S']:
        base=arrays[arm+'/initial_mocap'];used.add(arm+'/initial_mocap')
        for idx in range(1,7):
            key=f'{arm}/{idx}/action';action=arrays[key];used.add(key)
            if action.dtype!=np.float32 or not np.array_equal(action,(base+OFFSETS[idx-1]).astype(np.float32)):raise ValueError('Fixed absolute command differs')
            event=events[(0 if arm=='U' else 42)+idx*6]
            mocap=a(event['arrays']['mocap_pos'])
            if not np.array_equal(mocap[mapping['mocap_id'],:2],action.astype(np.float64)):raise ValueError('Command not the actual mocap target')
    expected_ops=[]
    for arm in ['U','S']:
        for idx in range(7):
            expected_ops += [(arm,idx,'copy','canonical_copy'),(arm,idx,'clone_refresh','canonical_copy')]
            if arm=='S':expected_ops.append((arm,idx,'copy','raw_copy'))
    if len(ops)!=35 or sum(o['kind']=='copy' for o in ops)!=21 or sum(o['kind']=='clone_refresh' for o in ops)!=14:raise ValueError('Fixed copy/refresh membership differs')
    previous_op_end=0
    for ordinal,(op,expected_op) in enumerate(zip(ops,expected_ops)):
        if (op['arm'],op['index'],op['kind'],op['role'])!=expected_op or op['ordinal']!=ordinal:raise ValueError('Native operation association differs')
        first=events[(0 if op['arm']=='U' else 42)+op['index']*6]
        if not previous_op_end<=op['start_ns']<=op['end_ns']<=first['start_ns']:raise ValueError('Native operation chronology differs')
        previous_op_end=op['end_ns'];s=snapshots[op['arm'],op['index'],'pre_render']
        if op['kind']=='copy':
            if not np.array_equal(a(op['source']),a(op['copied'])) or not np.array_equal(a(op['source']),a(op['source_after'])):raise ValueError('Copy state changed')
            if not np.array_equal(a(op['source']),s['live_integration']) or not np.array_equal(a(op['source_ee']),s['raw_ee']) or not np.array_equal(a(op['copied_ee']),s['raw_ee']):raise ValueError('Copy source not its checkpoint')
        elif op['kind']=='clone_refresh':
            if not np.array_equal(a(op['before']),a(op['after'])) or op['start_ns']>op['end_ns']:raise ValueError('Refresh advances integration')
            if not np.array_equal(a(op['before']),s['live_integration']) or not np.array_equal(a(op['before_ee']),s['raw_ee']) or not np.array_equal(a(op['after_ee']),s['canonical_ee']):raise ValueError('Canonical refresh not its checkpoint source')
        else:raise ValueError('Unknown native operation')
    from PIL import Image
    frame_map={};last_frame_end=0
    event_map={(e['arm'],e['index'],e['phase']):e for e in events}
    for ordinal,f in enumerate(frames):
        if f['ordinal']!=ordinal or f['id'] in frame_map or not last_frame_end<=f['start_ns']<=f['end_ns']:raise ValueError('Frame chronology/duplicate')
        last_frame_end=f['end_ns'];p=contained(run,f['path'])
        if sha(p)!=f['sha256']:raise ValueError('Frame file hash')
        with Image.open(p) as image:pixel=np.asarray(image)
        if pixel.shape!=(224,224,3) or pixel.dtype!=np.uint8 or array_sha(pixel)!=f['pixel_sha256']:raise ValueError('Actual RGB identity')
        if abs(f['sim_time']-expected_time(f['index']))>1e-12:raise ValueError('Frame state time')
        if f['id']!=f"{f['arm']}_{f['index']}_{f['observation_path']}_{f['camera']}" or f['camera'] not in ['top','side'] or f['observation_path'] not in ['raw','canonical']:raise ValueError('Frame identity fields')
        role='canonical_copy' if f['observation_path']=='canonical' else 'live' if f['arm']=='U' else 'raw_copy'
        if f['data_role']!=role:raise ValueError('Comparison frame data role')
        fv={k:a(ref) for k,ref in f['arrays'].items()};s=snapshots[f['arm'],f['index'],'pre_render']
        if not np.array_equal(fv['before_integration'],s['live_integration']) or not np.array_equal(fv['after_integration'],s['live_integration']):raise ValueError('Frame native state provenance')
        prefix=f['observation_path']
        if f['camera']=='top' and any(not np.array_equal(fv['before_'+k],s[prefix+'_'+k]) for k in ['ee','body_xy','body_xmat','site_xy']):raise ValueError('Frame derived source provenance')
        if f['camera']=='side':
            previous=frame_map[f"{f['arm']}_{f['index']}_{prefix}_top"]
            for k in ['ee','body_xy','body_xmat','site_xy']:
                if not np.array_equal(fv['before_'+k],a(previous['arrays']['after_'+k])):raise ValueError('Camera comparison source chain')
        changed=[k for k in ['ee','body_xy','body_xmat','site_xy'] if not np.array_equal(fv['before_'+k],fv['after_'+k])]
        if changed:observer_changes.append(dict(frame_id=f['id'],changed_fields=changed))
        if f['observation_path']==('raw' if f['arm']=='U' else 'canonical'):
            e=event_map[f['arm'],f['index'],f['camera']+'_render']
            if not e['start_ns']<=f['start_ns']<=f['end_ns']<=e['end_ns']:raise ValueError('Primary frame not in its observation phase')
        frame_map[f['id']]=f
    pixels_changed=False
    for arm in ['U','S']:
        for idx in range(7):
            for cam in ['top','side']:
                u=frame_map[f'{arm}_{idx}_raw_{cam}'];s=frame_map[f'{arm}_{idx}_canonical_{cam}']
                pixels_changed |=u['pixel_sha256']!=s['pixel_sha256']
    for i,check in enumerate(checks):
        arm=['U','S'][i//7];idx=i%7
        if (check['arm'],check['index'])!=(arm,idx):raise ValueError('Checkpoint membership')
        primary='raw' if arm=='U' else 'canonical'
        if check['primary_frame_ids']!=[f'{arm}_{idx}_{primary}_{cam}' for cam in ['top','side']]:raise ValueError('Primary observation path differs')
        s=snapshots[arm,idx,'pre_render'];xy=fk(s['joints'][None,:])[0]
        if not np.allclose(check['numpy_fk_xy'],xy,atol=1e-12,rtol=0):raise ValueError('Checkpoint FK summary differs from raw arrays')
        for stored,tag in [('raw_pre_predicate','raw'),('canonical_predicate','canonical')]:
            computed=predicate(s[tag+'_site_xy'],s[tag+'_predicate_xmat']);declared=check[stored]
            if declared.get('success') is not computed['success'] or any(abs(declared[k]-computed[k])>1e-12 for k in ['distance_m','yaw_deg']):raise ValueError('Checkpoint predicate summary differs from raw arrays')
    expected=dict(model=1,data_or_copy=22,renderer=1,reset_forward=2,
        controls=12,physics=600,renders=56,kinematics=14,camlight=14,teacher=0,neural=0,optimizer=0)
    if m['actual']!=expected or b['actual']!=expected:raise ValueError('Raw operation/counter ledger differs')
    if any(v>c['caps']['calls'][k] for k,v in expected.items()) or not 0<=m['wall_s']<180 or not 0<=b['wall_s']<180:raise ValueError('Hard budget violation')
    if set(arrays.files)!=used:raise ValueError('Unverified extra/missing raw array')
    arrays.close()
    state='OBSERVER_OR_PROVENANCE_FAIL' if observer_changes else 'CANONICAL_PARITY_FAIL' if maximum_can>1e-5 else 'NOT_REPRODUCED' if maximum_raw<=1e-5 else 'REFRESH_PHASE_SIGNATURE_REPRODUCED'
    result=dict(status='PASS_EVIDENCE_INTEGRITY',scientific_status=state,contract_digest=c['digest'],raw_max_error_m=maximum_raw,canonical_max_error_m=maximum_can,
        policy_pixels_changed=bool(pixels_changed),task_predicate_changed=raw_success!=canonical_success,phase_rows=phase_rows,
        observer_derived_changes=observer_changes,
        checkpoints=14,phase_events=84,frames=56,actual=expected,teacher_qualified=False,old_gates_changed=False,Q2_launch_allowed=False,
        native_replication='NOT_PERFORMED_BY_CPU_VERIFIER',source_sha256=sha(Path(__file__)),wall_s=time.monotonic()-start,
        evidence_origin=m.get('evidence_origin','UNKNOWN'),native_qualification_claim=m.get('evidence_origin')=='NATIVE_Q1_CAPTURE',
        verified_file_sha256=m['files_sha256'])
    result['audit_revision']='POST_CAPTURE_KEYFRAME_TIME_V2'
    result['reset_time_from_pinned_XML']=reset_time
    result['frozen_verifier_sha256']=sha(ROOT/'research/q1_sync/verify.py')
    result['original_verifier_failure_preserved']=True
    result['raw_native_run_mutated']=False
    result['replay_native_calls']=0
    if write_result:raise ValueError('CPU re-audit never writes or replaces frozen run results')
    return result

if __name__=='__main__':
    import json
    result=verify(RUN,load_contract())
    write(REPORT/'POST_CAPTURE_AUDIT_CANDIDATE.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ['phase_rows','verified_file_sha256']},ensure_ascii=False))
