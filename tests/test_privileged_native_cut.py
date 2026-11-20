"""CPU fixtures only; no actual MuJoCo/CUDA/model/world execution."""
import copy
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from contextlib import nullcontext
import numpy as np

from research.skill_recovery import common
from research.privileged_native_cut import native,geometry,config,search,runner,storage
from research.privileged_native_cut.ledger import Ledger,Paused,Exhausted
from research.privileged_native_cut.audit import audit
from research.teacher_state_effect.branch import integration


class Data:
    def __init__(self,time=0.):
        self.time=time;self.calls=0;self.qpos=np.arange(5,dtype=float);self.qvel=np.zeros(5);self.ctrl=self.qpos.copy()
        self.mocap_pos=np.array([[.15,0.,.05]])
        self.xpos=np.array([[.26,-.02,.01],[.25,0.,.001],[.15,0.,.05]])
        self.xmat=np.tile(np.eye(3).reshape(1,9),(3,1));self.yaw(.3)
    def yaw(self,a):self.xmat[0]=np.array([[math.cos(a),-math.sin(a),0],[math.sin(a),math.cos(a),0],[0,0,1]]).ravel()
    def __getstate__(self):
        d={n:getattr(self,n).tolist() for n in ('qpos','qvel','ctrl','mocap_pos','xpos','xmat')}
        return json.dumps(dict(d,time=self.time,calls=self.calls),sort_keys=True).encode()
    def __setstate__(self,b):
        d=json.loads(b);self.time=d.pop('time');self.calls=d.pop('calls')
        for n,v in d.items():setattr(self,n,np.asarray(v,dtype=float))
    def __copy__(self):
        x=Data.__new__(Data);x.__setstate__(self.__getstate__());return x


class MJ:
    mjtState=SimpleNamespace(mjSTATE_INTEGRATION=1)
    def __init__(self,success_after=None):self.success_after=success_after;self.real_calls=0
    def vector(self,d):return np.r_[d.time,d.calls,d.qpos,d.qvel,d.ctrl,d.mocap_pos.ravel(),d.xpos.ravel(),d.xmat.ravel()]
    def mj_stateSize(self,model,sig):return len(self.vector(Data()))
    def mj_getState(self,model,data,out,sig):out[:]=self.vector(data)
    def mj_step(self,model,d):
        self.real_calls+=1;d.calls+=1;d.time+=model.opt.timestep;d.qpos+=.000001
        d.xpos[2,:2]=d.mocap_pos[0,:2]
        if self.success_after is not None and d.calls>=self.success_after:
            d.xpos[0,:2]=d.xpos[1,:2];d.yaw(0.)


class Env:
    def __init__(self,mj,start=984):
        names={'T_block':0,'T_sign':1,'Fixed_Jaw':2}
        self.model=SimpleNamespace(body_pos=np.array([[.26,-.02,.01],[.25,0,.001],[.15,0,.05]]),
            body_quat=np.tile(np.array([1.,0,0,0]),(3,1)),opt=SimpleNamespace(timestep=.002),
            body=lambda n:SimpleNamespace(id=names[n]))
        self.data=Data(start*.1);self.current_step=start;self.max_steps=1000;self.target_xy=None
        self.mj=mj;self.act_ids=np.arange(5);self.mocap_id=0;self.np_random=np.random.default_rng(123)
        self.bad_render=False;self._obs=self.get_observation()
    def get_observation(self):
        value=255 if self.bad_render else self.data.calls%251
        self._obs=dict(cam_top=np.full((4,4,3),value,dtype=np.uint8),
            cam_side=np.full((4,4,3),value+1 if value<255 else 0,dtype=np.uint8),
            **{n:float(self.data.qpos[i]) for i,n in enumerate(common.STATE_NAMES)})
        return self._obs
    def step(self,action):
        self.data.mocap_pos[0,:2]=np.asarray(action,dtype=np.float32)
        for _ in range(50):
            self.data.ctrl[self.act_ids]=self.data.qpos[self.act_ids];self.mj.mj_step(self.model,self.data)
        self.current_step+=1;obs=self.get_observation()
        y=abs(np.degrees(np.arctan2(self.data.xmat[0,3],self.data.xmat[0,0])))
        hit=np.linalg.norm(self.data.xpos[0,:2]-self.data.xpos[1,:2])<=.015 and y<=5
        return obs,0,bool(hit),self.current_step>=1000,{}


class Backend:
    def __init__(self,start=984,success_after=None):
        self.mj=MJ(success_after);self.env=Env(self.mj,start)


class PrivilegedTests(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory(dir=common.ROOT/'.runtime',prefix='privileged_fixture_')
        self.root=Path(self.tmp.name);self.run=self.root/'run';self.case=dict(key='6101|recovery|1',cut_step=984)
        self.b=Backend();self.history=[copy.deepcopy(self.b.env._obs)]*2
        self.c=dict(digest='fixture',caps=dict(config.CAPS),case_caps={self.case['key']:dict(config.CASE_CAPS[config.CASES[0]['key']],live_controls=16,live_substeps=800)},
            cap_seconds=1800,case_seconds_cap=900,expert=config.expert_config(),cases=[self.case],
            camera_health=dict(min_std_uint8=0,max_zero_fraction=1),source_run=str(self.root/'source'),
            parity_atol=1e-10,truth_atol=1e-8,scope='synthetic fixture')
        self.clock=[0.];self.wall=[1000.]
        self.ledger=Ledger(self.run,self.c,clock=lambda:self.clock[0],wall=lambda:self.wall[0]);self.ledger.activate(self.case['key'])
        self.world=native.World(self.b)
    def tearDown(self):self.tmp.cleanup()
    def source(self):
        packet=native.capture(self.b,self.history);world=native.World(self.b)
        common.episode_unit(self.root/'source','cuts',self.case['key'],row={},arrays=native.arrays(packet))
        states=[world.truth()];ints=[integration(self.b)]
        actions=np.tile(self.b.env.data.mocap_pos[0,:2].astype(np.float32),(6,1))
        for action in actions:
            self.b.env.step(action);states.append(world.truth());ints.append(integration(self.b))
        data={}
        for n in storage.TRACE:
            values=np.asarray([s[n] for s in states]);data[n]=np.zeros((self.case['cut_step']+7,)+values.shape[1:]);data[n][self.case['cut_step']:]=values
        data['integration']=np.zeros((self.case['cut_step']+7,len(ints[0])));data['integration'][self.case['cut_step']:]=ints
        data['action_xy']=np.zeros((self.case['cut_step']+6,2),dtype=np.float32);data['action_xy'][self.case['cut_step']:]=actions
        common.episode_unit(self.root/'source','sources',self.case['key'],row={},arrays=data)
        self.history=native.restore(self.b,packet,lambda:None)
        return packet
    def run_case(self):return runner.continue_case(self.run,self.c,self.case,native.World(self.b),self.ledger)
    def test_original_planner_path_order_matches96_prepared_targets(self):
        report=common.read_json(common.ROOT/'reports/privileged_native_cut_feasibility_20261015/STATIC_PLANNING_COST.json')
        for row in report['rows']:
            truth=dict(block_xy=np.array(row['block_xy']),target_xy=np.array(row['goal_xy']),
                block_yaw=np.radians(row['signed_yaw_deg']),target_yaw=0.,mocap_xy=np.array(row['mocap_xy_from_last_verified_source_action']))
            paths=geometry.paths(truth,row['first_primitive_seed'],report['expert_config'])
            self.assertEqual([geometry.path_hash(x) for x in paths],row['proposed_float32_path_sha256'])
    def test_arbitrary_step_native_roundtrip_and_actual_rerender(self):
        self.b.env.current_step=985;packet=native.capture(self.b,self.history)
        q=native.from_arrays(native.arrays(packet));self.b.env.current_step=999;self.b.env.data.qpos+=10
        out=native.restore(self.b,q,lambda:None)
        self.assertEqual(self.b.env.current_step,985);self.assertEqual(len(out),2)
        self.assertTrue(np.array_equal(integration(self.b),packet['integration']))
    def test_bad_actual_render_and_budget_failure_do_not_substitute_pixels(self):
        packet=native.capture(self.b,self.history);self.b.env.bad_render=True
        with self.assertRaisesRegex(native.TechnicalError,'rerendered'):native.restore(self.b,packet,lambda:None)
        self.b.env.bad_render=False;self.b.env.current_step=999
        def denied():raise Exhausted('cap')
        with self.assertRaises(Exhausted):native.restore(self.b,packet,denied)
        self.assertEqual(self.b.env.current_step,999)
    def test_trial_copy_is_independent_and_exactly50_substeps_per_control(self):
        before=native.fingerprint(self.b,self.history);d=self.world.trial();count=[0]
        self.world.advance(d,np.array([.2,0],dtype=np.float32),lambda:count.__setitem__(0,count[0]+1))
        self.assertEqual(count[0],50);self.assertEqual(d.calls,50);self.assertEqual(self.b.env.data.calls,0)
        self.assertEqual(before,native.fingerprint(self.b,self.history))
    def test_actual_timestep_mismatch_refused(self):
        self.b.env.model.opt.timestep=.001
        with self.assertRaisesRegex(native.TechnicalError,'timestep'):native.World(self.b)
    def test_fixed_trial_cache_avoids_repeated_physics(self):
        path=np.tile(np.array([.2,0],dtype=np.float32),(3,1))
        q,a=search.trial(self.run,self.c,self.case,self.world,self.history,self.ledger,'trial',path)
        calls=self.b.mj.real_calls
        q2,a2=search.trial(self.run,self.c,self.case,self.world,self.history,self.ledger,'trial',path)
        self.assertEqual(q,q2);self.assertEqual(self.b.mj.real_calls,calls)
        self.assertEqual(self.ledger.state['actual_trial_controls'],3);self.assertEqual(self.ledger.state['used']['trial_controls'],3)
    def test_cached_trial_refuses_changed_state_or_path(self):
        path=np.tile(np.array([.2,0],dtype=np.float32),(2,1));search.trial(self.run,self.c,self.case,self.world,self.history,self.ledger,'trial',path)
        with self.assertRaisesRegex(native.TechnicalError,'identity'):search.trial(self.run,self.c,self.case,self.world,self.history,self.ledger,'trial',path+.001)
        self.b.env.data.qpos+=.01;self.b.env.get_observation();history=[self.history[0],self.b.env._obs]
        with self.assertRaisesRegex(native.TechnicalError,'identity'):search.trial(self.run,self.c,self.case,self.world,history,self.ledger,'trial',path)
    def test_trial_live_mutation_is_technical_failure(self):
        actual=self.world.advance
        def mutate(d,a,cb):actual(d,a,cb);self.b.env.data.qpos[0]+=1
        self.world.advance=mutate
        with self.assertRaisesRegex(native.TechnicalError,'mutated live'):
            search.trial(self.run,self.c,self.case,self.world,self.history,self.ledger,'trial',np.array([[.2,0]],dtype=np.float32))
        self.assertIsNotNone(self.ledger.state['pending_trial']);self.assertFalse((self.run/'units/trials').exists())
    def test_invalid_trial_retains_raw_failure_and_separates_actual_from_reserved(self):
        real=self.world.advance
        def invalid(d,a,cb):
            real(d,a,cb);d.qpos[0]=np.nan;raise native.InvalidPhysics('synthetic invalid physics')
        self.world.advance=invalid
        row,a=search.trial(self.run,self.c,self.case,self.world,self.history,self.ledger,'invalid',np.tile(np.array([.2,0],dtype=np.float32),(3,1)))
        self.assertEqual(row['status'],'INVALID_TRIAL');self.assertIsNone(row['cost'])
        self.assertEqual(row['reserved_controls'],3);self.assertEqual(row['completed_controls'],1)
        self.assertEqual(row['completed_substeps'],50);self.assertTrue(np.isnan(a['invalid_qpos'][0]))
        self.assertEqual(self.ledger.state['used']['trial_controls'],3);self.assertEqual(self.ledger.state['actual_trial_controls'],1)
    def test_corrupt_checkpoint_slot_falls_back_to_previous_complete_slot(self):
        packet=native.capture(self.b,self.history);trace=storage.trace_arrays([self.world.truth()],[integration(self.b)],[])
        trace.update(trial_key=np.array([],dtype='<U200'),trial_lane=np.array([],dtype=np.int64))
        state=dict(phase='qualification',sweep=0,candidate_cursor=0,selected_trial=None,path_offset=0)
        for revision in (1,2,3):storage.save_checkpoint(self.run,self.c,self.case,packet,dict(state,revision=revision),trace)
        key=hashlib.sha256(self.case['key'].encode()).hexdigest()+':1';stem=hashlib.sha256(key.encode()).hexdigest()
        (self.run/'units/checkpoints'/(stem+'.npz')).write_bytes(b'interrupted replacement')
        row,_,_=storage.load_checkpoint(self.run,self.c,self.case);self.assertEqual(row['revision'],2)
    def test_negative_trial_reservation_refused_before_counts(self):
        before=copy.deepcopy(self.ledger.state['used'])
        with self.assertRaises(ValueError):self.ledger.begin_trial('bad',{},-1)
        self.assertEqual(before,self.ledger.state['used'])
    def test_unknown_physics_reservation_retained_and_identity_fixed(self):
        identity=dict(case_key=self.case['key'],path_sha256='same',live_fingerprint='same')
        self.ledger.begin_trial('x',identity,3);self.ledger.reconcile_pending()
        self.assertEqual(self.ledger.state['unknown_trial_reserved_controls'],3)
        before=copy.deepcopy(self.ledger.state['used'])
        with self.assertRaisesRegex(ValueError,'cannot change'):self.ledger.begin_trial('x',dict(identity,path_sha256='other'),3)
        self.assertEqual(before,self.ledger.state['used'])
        row=self.ledger.begin_trial('x',identity,3);row.update(completed_controls=3,completed_substeps=150)
        common.episode_unit(self.run,'trials','x',row=row,arrays={});self.ledger.reconcile_pending()
        self.assertEqual(self.ledger.state['used']['trial_controls'],6);self.assertEqual(self.ledger.state['actual_trial_controls'],3)
        with self.assertRaises(Exhausted):self.ledger.begin_trial('x',identity,3)
    def test_case_trial_cap_stops_before_copy_or_physics(self):
        self.ledger.state['case_used'][self.case['key']]['trial_controls']=40006
        calls=self.b.mj.real_calls
        with self.assertRaises(Exhausted):search.trial(self.run,self.c,self.case,self.world,self.history,self.ledger,'x',np.array([[.2,0]],dtype=np.float32))
        self.assertEqual(calls,self.b.mj.real_calls);self.assertIsNone(self.ledger.state['pending_trial'])
    def test_named_sweep_reservation_is_not_duplicated(self):
        self.ledger.reserve_sweep('sweep');self.ledger.reserve_sweep('sweep')
        self.assertEqual(self.ledger.state['used']['planning_sweeps'],1)
    def test_clean_pause_excludes_wait_and_crash_charges_active_case(self):
        self.clock[0]=5;self.ledger.close();self.wall[0]+=1000
        clean=Ledger(self.run,self.c,clock=lambda:self.clock[0],wall=lambda:self.wall[0]);self.assertEqual(clean.state['spent_seconds'],5)
        clean.save();self.wall[0]+=10;self.clock[0]+=10
        resumed=Ledger(self.run,self.c,clock=lambda:self.clock[0],wall=lambda:self.wall[0])
        self.assertEqual(resumed.state['spent_seconds'],15);self.assertEqual(resumed.state['case_seconds'][self.case['key']],15)
        self.clock[0]+=900
        with self.assertRaises(Exhausted):resumed.boundary()
    def test_archived_control_qualification_uses_only6_trial_controls(self):
        self.source();calls=self.b.mj.real_calls
        runner.qualification(self.run,self.c,self.case,self.world,self.history,self.ledger)
        self.assertEqual(self.b.mj.real_calls-calls,300);self.assertEqual(self.ledger.state['used']['live_controls'],0)
        self.assertEqual(self.b.env.current_step,984)
    def test_archived_control_mismatch_is_technical(self):
        self.source();path=self.root/'source';row,a=common.episode_unit(path,'sources',self.case['key']);a['integration'][985,0]+=1
        common.episode_unit(path,'sources',self.case['key'],row=row,arrays=a)
        with self.assertRaisesRegex(native.TechnicalError,'archived'):runner.qualification(self.run,self.c,self.case,self.world,self.history,self.ledger)
    def test_full_horizon_failure_and_saved_provenance_audit(self):
        self.source();row=self.run_case();self.assertEqual(row['outcome'],'COMPLETE_HORIZON_NO_SUCCESS');self.assertEqual(row['controls'],16)
        result=audit(self.run,self.c,self.ledger.state);self.assertEqual(result['committed_live_controls'],16)
    def test_first_joint_success_stops_exactly_and_is_not_demo_qualification(self):
        self.b=Backend(success_after=500);self.world=native.World(self.b);self.history=[copy.deepcopy(self.b.env._obs)]*2
        self.source();row=self.run_case();self.assertEqual(row['outcome'],'FIRST_JOINT_SUCCESS_WITNESSED');self.assertEqual(row['controls'],10)
        self.assertEqual(row['first_success_absolute_step'],994);audit(self.run,self.c,self.ledger.state)
    def test_sweep_cap_is_censored_with_zero_live_actions(self):
        self.source();self.c['expert']=dict(self.c['expert'],max_primitives=0)
        row=self.run_case();self.assertEqual(row['outcome'],'INCOMPLETE_RESOURCE_OR_PLANNING_CAP');self.assertEqual(row['controls'],0)
        audit(self.run,self.c,self.ledger.state)
    def test_pause_after_trial_and_resume_skips_committed_predictions(self):
        self.source();real=search.trial;flag=[False]
        def stop(*args,**kw):
            out=real(*args,**kw)
            if not kw.get('qualification') and not flag[0]:flag[0]=True;(self.run/'STOP').write_text('fixture')
            return out
        with patch.object(search,'trial',side_effect=stop):
            with self.assertRaises(Paused):self.run_case()
        used=self.ledger.state['used']['candidate_attempts'];self.assertEqual(used,1)
        self.ledger.close();(self.run/'STOP').unlink()
        fresh=Ledger(self.run,self.c);fresh.activate(self.case['key'])
        row=runner.continue_case(self.run,self.c,self.case,native.World(self.b),fresh)
        self.assertEqual(row['controls'],16);self.assertEqual(fresh.state['used']['planning_sweeps'],3)
        audit(self.run,self.c,fresh.state)
    def test_pause_mid_live_primitive_preserves_queue_and_matches_continuous(self):
        self.b.env.data.mocap_pos[0,0]=.09;self.b.env.data.xpos[2,0]=.09
        self.source();real=runner.persist;flag=[False]
        def stop(run,c,case,world,history,state,trace):
            real(run,c,case,world,history,state,trace)
            if len(trace['action_xy'])==6 and not flag[0]:flag[0]=True;(run/'STOP').write_text('fixture')
        with patch.object(runner,'persist',side_effect=stop):
            with self.assertRaises(Paused):self.run_case()
        old=storage.load_checkpoint(self.run,self.c,self.case);self.assertEqual(old[0]['phase'],'live');self.assertEqual(old[0]['path_offset'],6)
        first=old[2]['action_xy'].copy();self.ledger.close();(self.run/'STOP').unlink()
        fresh=Ledger(self.run,self.c);fresh.activate(self.case['key'])
        row=runner.continue_case(self.run,self.c,self.case,native.World(self.b),fresh)
        _,a=common.episode_unit(self.run,'cases',self.case['key']);self.assertTrue(np.array_equal(a['action_xy'][:6],first))
        self.assertEqual(row['controls'],16);self.assertEqual(fresh.state['used']['live_controls'],16);audit(self.run,self.c,fresh.state)
        baseline=self.root/'continuous';base_ledger=Ledger(baseline,self.c);base_ledger.activate(self.case['key'])
        runner.continue_case(baseline,self.c,self.case,native.World(Backend()),base_ledger)
        _,expected=common.episode_unit(baseline,'cases',self.case['key'])
        for name,value in a.items():self.assertTrue(np.array_equal(value,expected[name]),name)
        self.assertEqual(fresh.state['used']['candidate_attempts'],base_ledger.state['used']['candidate_attempts'])
    def test_live_fault_replay_is_charged_and_censored_before_false_full_failure(self):
        self.source();real=self.b.env.step;calls=[0]
        def crash(action):
            calls[0]+=1
            if calls[0]==3:raise RuntimeError('synthetic abrupt exit before physical step')
            return real(action)
        self.b.env.step=crash
        with self.assertRaisesRegex(RuntimeError,'abrupt'):self.run_case()
        self.assertEqual(self.ledger.state['used']['live_controls'],3)
        row=runner.continue_case(self.run,self.c,self.case,native.World(Backend()),self.ledger)
        self.assertEqual(row['outcome'],'INCOMPLETE_RESOURCE_OR_PLANNING_CAP')
        self.assertEqual(row['controls'],13);self.assertEqual(row['last_step'],997)
        self.assertEqual(self.ledger.state['used']['live_controls'],16);audit(self.run,self.c,self.ledger.state)
    def test_resource_censor_keeps_prior_checkpoint_trace(self):
        self.source();packet=native.capture(self.b,self.history);trace=storage.trace_arrays([self.world.truth()],[integration(self.b)],[])
        trace.update(trial_key=np.array([],dtype='<U200'),trial_lane=np.array([],dtype=np.int64))
        state=dict(revision=0,phase='qualification',sweep=0,candidate_cursor=0,selected_trial=None,path_offset=0)
        storage.save_checkpoint(self.run,self.c,self.case,packet,state,trace)
        row=runner.unstarted_case(self.run,self.c,self.case,'restore allowance exhausted')
        self.assertTrue(row['native_entry_verified']);self.assertEqual(row['last_step'],984)
    def test_contract_authority_and_scope_refusal(self):
        c=dict(schema='privileged-native-cut-v1',run=config.RUN.relative_to(config.ROOT).as_posix(),cases=config.CASES,caps=config.CAPS,
            case_caps=config.CASE_CAPS,cap_seconds=1800,case_seconds_cap=900,substeps=50,end_absolute_step=1000,success_dxy_m=.015,
            success_yaw_deg=5.,expert=config.expert_config(),parity_atol=1e-10,truth_atol=1e-8,reset_calls=0,new_reset_ids=0,
            DDPM_queries=0,student_forwards=0,optimizer_updates=0,automatic_downstream=False,demonstration_quality_gate_passed=False,max_trial_attempts=2,
            status='PREPARED_NOT_AUTHORIZED',launch_authorized=False)
        c['digest']=config.digest(c)
        with self.assertRaisesRegex(ValueError,'human launch'):config.shape(c,authorized=True)
        c['automatic_downstream']=True;c['digest']=config.digest({k:v for k,v in c.items() if k!='digest'})
        with self.assertRaisesRegex(ValueError,'scope'):config.shape(c)
    def test_cached_root_finalization_skips_native_constructor_and_updates_heartbeat(self):
        self.source();self.run_case();self.ledger.close()
        common.write_json(self.run/'MANIFEST.json',dict(task='privileged-native-cut',contract_digest='fixture'))
        common.write_json(self.run/'heartbeat.json',dict(episode_step=990))
        with patch.object(config,'RUN',self.run),patch.object(config,'validate',return_value=self.c),patch.object(common,'worker_session',return_value=nullcontext()),patch('spatial.backend.RealBackend',side_effect=AssertionError('committed cases constructed backend')):
            runner.execute(self.c,resume=True)
        hb=common.read_json(self.run/'heartbeat.json')
        self.assertEqual(hb['episode_step'],1000);self.assertEqual(hb['episodes_done'],1)
        self.assertEqual(common.read_json(self.run/'PIPELINE_STATE.json')['cases_complete'],1)
    def test_duplicate_actual_owner_refused_before_manifest_or_state_write(self):
        with patch.object(config,'RUN',self.run),patch.object(config,'validate',return_value=self.c),patch.object(common,'owner_alive',return_value=True):
            with self.assertRaisesRegex(ValueError,'actual worker retained'):runner.execute(self.c)
        self.assertFalse((self.run/'MANIFEST.json').exists())
        self.assertFalse((self.run/'PIPELINE_STATE.json').exists())


if __name__=='__main__':unittest.main()
