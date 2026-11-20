from pathlib import Path
import numpy as np
from research.skill_recovery import common
from research.fte_followup.recovery_validation import ResetGuard
from research.perception_lifecycle.probe import bound_release
from research.p1_closeout.runtime import Budget,Paused,progress
from research.teacher_stability.runner import array_hash
from . import config,forces

class ContactObserver:
    def __init__(self,backend,start):
        self.backend=backend;self.model=backend.env.model;self.data=backend.env.data;self.start=start;self.action_index=-1;self.substep=0;self.total_recorded_steps=0;self.rows=[]
        self.block=self.model.body('T_block').id;self.blocks=forces.subtree(self.model.body_parentid,self.block)
        self.robot_root,self.robots=forces.robot_root(self.model.body_parentid,backend.ee,self.block)
        self.geom_names={str(i):self.model.geom(i).name or f'geom_{i}' for i in range(self.model.ngeom)}
        self.body_names={str(i):self.model.body(i).name or f'body_{i}' for i in range(self.model.nbody)}
    def sample(self):
        if self.action_index<self.start:return
        import mujoco
        self.total_recorded_steps+=1;self.substep+=1
        com=self.data.xipos[self.block].copy();goal=self.data.xpos[self.backend.env.sign_body,:2]-self.data.xpos[self.block,:2]
        norm=np.linalg.norm(goal);unit=goal/max(norm,1e-12)
        for index in range(self.data.ncon):
            contact=self.data.contact[index];b1=int(self.model.geom_bodyid[contact.geom1]);b2=int(self.model.geom_bodyid[contact.geom2])
            if not ((b1 in self.blocks and b2 in self.robots) or (b2 in self.blocks and b1 in self.robots)):continue
            local=np.zeros(6);mujoco.mj_contactForce(self.model,self.data,index,local)
            force,moment=forces.world_wrench(contact.frame,local,b2 in self.blocks,contact.pos,com)
            self.rows.append((self.action_index,self.substep,float(self.data.time),int(contact.geom1),int(contact.geom2),b1,b2,int(contact.efc_address),
                contact.pos.copy(),np.asarray(contact.frame).reshape(3,3).copy(),local,force,moment,com.copy(),unit.copy()))
    def arrays(self):
        columns=['action_index','substep','physics_time','geom1','geom2','body1','body2','efc_address','contact_pos','contact_frame','local_wrench','block_force_world','block_moment_world','block_com','goal_unit_xy']
        shapes=[(),(),(),(),(),(),(),(),(3,),(3,3),(6,),(3,),(3,),(3,),(2,)]
        ints={0,1,3,4,5,6,7};out={}
        for index,(name,shape) in enumerate(zip(columns,shapes)):
            dtype=np.int64 if index in ints else np.float64
            out[name]=np.asarray([r[index] for r in self.rows],dtype=dtype).reshape((-1,)+shape)
        return out

def summarize(arrays,dt):
    active=np.asarray(arrays['efc_address'])>=0;force=np.asarray(arrays['block_force_world']);moment=np.asarray(arrays['block_moment_world'])
    yaw=np.asarray(arrays['trajectory_yaw_error_deg']);distance=np.asarray(arrays['trajectory_dxy'])
    indices=np.column_stack([arrays['action_index'][active],arrays['substep'][active]])
    _,inverse=np.unique(indices,axis=0,return_inverse=True)
    net_moment=np.bincount(inverse,weights=moment[active,2])
    return {'contact_samples':len(force),'active_contact_samples':int(active.sum()),'contact_high_level_actions':int(len(np.unique(arrays['action_index']))),
        'signed_angular_impulse_Nms':float(net_moment.sum()*dt),'absolute_angular_impulse_Nms':float(np.abs(net_moment).sum()*dt),
        'absolute_individual_contact_angular_impulse_Nms':float(np.abs(moment[active,2]).sum()*dt),
        'goal_projected_impulse_Ns':float(np.sum(np.sum(force[active,:2]*arrays['goal_unit_xy'][active],axis=1))*dt),
        'max_yaw_error_deg':float(yaw[600:].max()),'min_distance_mm':float(distance[600:].min()*1000),'final_distance_mm':float(distance[-1]*1000),
        'final_yaw_error_deg':float(yaw[-1]),'peak_robot_contact_moment_Nm':float(np.abs(net_moment).max()) if active.any() else 0.}

def execute(cfg,run,*,stop_after=None):
    import mujoco
    from spatial.backend import RealBackend
    run=Path(run);budget=Budget(run,cfg['cap_hours']);budget.tick();direction=forces.gravity_check();summary={};rows=[];backend=None
    try:
        for entry in cfg['selection']:
            budget.tick();saved=common.episode_unit(run,'contact_replays',entry['id'])
            if saved:
                row,arrays=saved;summary[entry['id']]=summarize(arrays,row['physics_dt']);rows.append(row);continue
            if backend is None:backend=RealBackend('cuda')
            _,source=common.episode_unit(entry['source_run'],entry['source_stage'],entry['source_key'])
            if len(source['action_xy'])!=entry['steps']:raise ValueError('N19 source action length mismatch')
            backend.env.max_steps=1000;guard=ResetGuard(backend,entry['initial_state_sha256']);obs=guard.reset(common.condition_for_cell('home'),entry['seed'])
            observer=ContactObserver(backend,cfg['record_after_action']);original=mujoco.mj_step;truths=[backend.truth(obs)];observed_actions=[]
            def observed_step(model,data,*args,**kwargs):
                original(model,data,*args,**kwargs)
                if model is observer.model and data is observer.data:observer.sample()
            mujoco.mj_step=observed_step
            try:
                for index,action in enumerate(source['action_xy']):
                    if index%6==0:budget.tick();progress(run,'N19 exact action/contact replay',unit=entry['id'],samples_done=len(rows),samples_planned=5,episode_step=index)
                    observer.action_index=index;observer.substep=0;obs,_,terminated,truncated,_=backend.env.step(action)
                    truth=backend.truth(obs);truths.append(truth);observed_actions.append(action.copy())
                    for key in ('dxy','yaw_error_deg','block_xy','target_xy','ee_xy','joint_state'):
                        if not np.allclose(truth[key],source[key][index+1],atol=cfg['trace_tolerance'],rtol=0):raise ValueError('N19 exact replay state mismatch: '+key)
                    if (terminated or truncated) and index!=entry['steps']-1:raise ValueError('N19 stored path terminates early')
                if bool(terminated)!=entry['success']:raise ValueError('N19 scripted source completion mismatch')
            finally:mujoco.mj_step=original
            arrays=observer.arrays();arrays.update(action_xy=np.asarray(observed_actions),trajectory_dxy=np.asarray([t['dxy'] for t in truths]),trajectory_yaw_error_deg=np.asarray([t['yaw_error_deg'] for t in truths]),
                trajectory_block_xy=np.asarray([t['block_xy'] for t in truths]),trajectory_target_xy=np.asarray([t['target_xy'] for t in truths]),trajectory_ee_xy=np.asarray([t['ee_xy'] for t in truths]),
                trajectory_block_yaw=np.asarray([t['block_yaw'] for t in truths]),trajectory_target_yaw=np.asarray([t['target_yaw'] for t in truths]))
            delta=arrays['trajectory_block_yaw']-arrays['trajectory_target_yaw'];arrays['trajectory_signed_yaw_error_deg']=np.rad2deg(np.arctan2(np.sin(delta),np.cos(delta)))
            if not np.array_equal(arrays['action_xy'],source['action_xy']):raise ValueError('N19 applied source actions differ')
            dt=float(backend.env.model.opt.timestep);per_action=int(.1/dt);expected_substeps=(entry['steps']-600)*per_action
            if observer.total_recorded_steps!=expected_substeps:raise ValueError('N19 full interaction substep coverage failure')
            row={'id':entry['id'],'source_key':entry['source_key'],'source_success':entry['success'],'initial_state_sha256':guard.fingerprint,'action_sha256':array_hash(arrays['action_xy']),
                'steps':entry['steps'],'physics_dt':dt,'physics_substeps_per_action':per_action,'recorded_physics_substeps':observer.total_recorded_steps,'robot_root':observer.robot_root,
                'robot_bodies':sorted(observer.robots),'block_bodies':sorted(observer.blocks),'geom_names':observer.geom_names,'body_names':observer.body_names,'teacher_action_queries':0}
            row.update(body_parentid=backend.env.model.body_parentid.tolist(),geom_bodyid=backend.env.model.geom_bodyid.tolist(),ee_body=backend.ee,block_body=observer.block)
            common.episode_unit(run,'contact_replays',entry['id'],row=row,arrays=arrays);summary[entry['id']]=summarize(arrays,dt);rows.append(row);budget.tick()
            if stop_after is not None and len(rows)==stop_after:raise Paused('isolated completed replay pause')
        result={'status':'COMPLETE','contract_digest':cfg['digest'],'rows':rows,'summary':summary,'reading':config.decide(cfg,summary),'force_direction_check':direction,
            'teacher_action_queries':0,'training_updates':0,'scope':cfg['scope']}
        budget.tick();common.write_json(run/'RESULT.json',result);return result
    finally:
        if backend is not None:bound_release(backend)
