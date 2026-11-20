import json
from pathlib import Path
import numpy as np
from research.skill_recovery import common
from research.contact_path import config,forces,runner
from research.teacher_stability.runner import array_hash

def audit():
    cfg=config.load();config.validate(cfg);run=config.RUN;child=run/'evaluation';state=common.read_json(run/'PIPELINE_STATE.json')
    if state['status']!='COMPLETE' or common.owner_alive(run) or common.owner_alive(child):raise ValueError('N19 not complete/released')
    if common.sha256_file(run/'RESULT.json')!=state['result_sha256'] or common.sha256_file(child/'RESULT.json')!=state['stages']['evaluation']['sha256']:raise ValueError('N19 parent/child SHA drift')
    result=common.read_json(run/'RESULT.json');summary={};geometry={};substeps=0
    for entry in cfg['selection']:
        row,a=common.episode_unit(child,'contact_replays',entry['id']);_,source=common.episode_unit(entry['source_run'],entry['source_stage'],entry['source_key'])
        if row['initial_state_sha256']!=entry['initial_state_sha256'] or row['steps']!=entry['steps'] or row['source_success']!=entry['success']:raise ValueError('N19 source identity/outcome mismatch')
        if not np.array_equal(a['action_xy'],source['action_xy']) or array_hash(a['action_xy'])!=row['action_sha256']:raise ValueError('N19 exact action provenance mismatch')
        mapping={'trajectory_dxy':'dxy','trajectory_yaw_error_deg':'yaw_error_deg','trajectory_block_xy':'block_xy','trajectory_target_xy':'target_xy','trajectory_ee_xy':'ee_xy','trajectory_signed_yaw_error_deg':'signed_yaw_error_deg'}
        for new,old in mapping.items():
            if not np.allclose(a[new],source[old],atol=cfg['trace_tolerance'],rtol=0):raise ValueError('N19 full physical replay mismatch: '+old)
        expected=(entry['steps']-600)*int(.1/row['physics_dt'])
        if row['recorded_physics_substeps']!=expected or row['physics_substeps_per_action']!=int(.1/row['physics_dt']):raise ValueError('N19 interaction substep coverage mismatch')
        substeps+=expected
        root,robot=forces.robot_root(np.asarray(row['body_parentid']),row['ee_body'],row['block_body']);blocks=forces.subtree(np.asarray(row['body_parentid']),row['block_body'])
        if root!=row['robot_root'] or robot!=set(row['robot_bodies']) or blocks!=set(row['block_bodies']):raise ValueError('N19 contact body scope mismatch')
        n=len(a['action_index'])
        if n:
            if np.any(a['action_index']<600) or np.any(a['action_index']>=entry['steps']) or np.any(a['substep']<1) or np.any(a['substep']>row['physics_substeps_per_action']):raise ValueError('N19 contact sample time indexing')
            geom_body=np.asarray(row['geom_bodyid'])
            if not np.array_equal(geom_body[a['geom1']],a['body1']) or not np.array_equal(geom_body[a['geom2']],a['body2']):raise ValueError('N19 geom/body binding drift')
            valid1=np.isin(a['body1'],list(blocks))&np.isin(a['body2'],list(robot));valid2=np.isin(a['body2'],list(blocks))&np.isin(a['body1'],list(robot))
            if not np.all(valid1|valid2):raise ValueError('N19 unrelated contact admitted')
            frame=a['contact_frame'];identity=frame@frame.transpose(0,2,1)
            if not np.allclose(identity,np.eye(3),atol=1e-8):raise ValueError('N19 contact frame orthogonality')
            sign=np.where(valid2,1.,-1.)[:,None]
            world=sign*np.einsum('nji,nj->ni',frame,a['local_wrench'][:,:3]);intrinsic=sign*np.einsum('nji,nj->ni',frame,a['local_wrench'][:,3:])
            moment=intrinsic+np.cross(a['contact_pos']-a['block_com'],world)
            if not np.allclose(world,a['block_force_world'],atol=1e-10) or not np.allclose(moment,a['block_moment_world'],atol=1e-10):raise ValueError('N19 world wrench/frame/sign recomputation drift')
            planar=np.sqrt((world[:,:2]**2).sum(axis=1));denom=float(planar.sum()*row['physics_dt']);metric=runner.summarize(a,row['physics_dt'])
            block_geoms=np.where(valid2,a['geom2'],a['geom1']);labels={row['geom_names'][str(g)]:int(np.count_nonzero(block_geoms==g)) for g in np.unique(block_geoms)}
            geometry[entry['id']]={'block_geom_contact_counts':labels,'planar_force_magnitude_impulse_Ns':denom,
                'effective_net_moment_lever_mm':metric['absolute_angular_impulse_Nms']/denom*1000 if denom else None,'scope':'descriptive ratio of net moment integral to contact-force magnitude; not a contact point or causal effect'}
        else:geometry[entry['id']]={'block_geom_contact_counts':{},'planar_force_magnitude_impulse_Ns':0.,'effective_net_moment_lever_mm':None}
        summary[entry['id']]=runner.summarize(a,row['physics_dt'])
    reading=config.decide(cfg,summary)
    if summary!=result['summary'] or reading!=result['reading']:raise ValueError('N19 contact-profile recomputation mismatch')
    check=result['force_direction_check']
    if check['status']!='PASS' or abs(check['support_force_world_N'][2]-9.81)>.5:raise ValueError('N19 gravity direction convention check')
    budget=common.read_json(child/'budget_ledger.json')
    if budget['cap_seconds']!=1200 or budget['spent_seconds']>1200:raise ValueError('N19 active time ceiling')
    report={'status':'PASS','replays_verified':5,'interaction_physics_substeps_verified':substeps,'reading':reading,'summary':summary,'geometry':geometry,
        'force_direction_check':check,'budget':budget,'teacher_queries':0,'training_updates':0,'scope':cfg['scope']}
    out=common.ROOT/'reports/contact_path_20261011';common.write_json(out/'N19_RAW_AUDIT.json',report)
    lines=['# N19: contact path and rotational disturbance','','Five newly instrumented scripted paths exactly matched their source actions, complete physical traces and original completion/truncation outcomes. Every physics substep after600 was counted; read-only force extraction did not add simulation steps.','',
        '| Path | Active contact samples | Net absolute angular impulse (N m s) | Goal-projected robot impulse (N s) | Maximum yaw error (degrees) |','|---|---:|---:|---:|---:|']
    for name,s in summary.items():lines.append(f"| {name} | {s['active_contact_samples']} | {s['absolute_angular_impulse_Nms']:.6f} | {s['goal_projected_impulse_Ns']:.6f} | {s['max_yaw_error_deg']:.3f} |")
    lines+=['','## Registered reading','',f"**{reading['reading']}**. {reading['rule']}.",'',
        f"Interaction physics substeps verified{str(substeps)}; teacher queries0; training updates0; active time{budget['spent_seconds']:.2f}/1200 seconds.",
        '', '## Wrench convention and scope','', 'The native1kg sphere/plane check recovered upward9.81N support. World-frame force uses the transpose of the contact-frame basis and changes sign for geom1; COM moment includes the intrinsic torque and contact lever arm. See the [MuJoCo contact-force API](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mj-contactforce) and [contact sign convention](https://mujoco.readthedocs.io/en/stable/computation/index.html#contact).',
        'Impulses are sums of solver-sampled robot-contact wrenches over the fully recorded interaction substeps. Opposing contact moments are summed at each substep before absolute integration. Table and gravity contacts are excluded, so these are not the total external body impulse. Body transforms and wrenches use the environment cached solved-state convention; no extra forward updates were applied.',
        '', '## Scientific limits and next decision','', 'The failed candidate has strong rotational disturbance while its initial positional progress is real. This contact profile supports an orientation/contact-sensitive failure description, not a causal treatment effect or a new learned method. These are one reused known state and saved policies; no new rollout success was generated.',
        'Before selecting a new method, compare where valid supervised target windows lie relative to actual contact. A gap at the terminal contact phase would motivate explicit legal partial-target supervision rather than adding updates to the closed N18 recipe. Simulator contact truth may diagnose or label data but must not silently become an inference input.','']
    (out/'N19_RESULT_REPORT.md').write_text('\n'.join(lines),encoding='utf-8');print(json.dumps({k:report[k] for k in ('status','replays_verified','reading','interaction_physics_substeps_verified')}));return report

if __name__=='__main__':audit()
