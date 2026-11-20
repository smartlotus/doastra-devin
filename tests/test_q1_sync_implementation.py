"""Model-free raw-evidence fixtures. Never import MuJoCo, torch or a backend."""
from pathlib import Path
import copy
import importlib.util
import json
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
from research.q1_sync.common import ROOT,JOINTS,PHASES,OFFSETS,array_sha,sha,write,digest,Budget
from research.q1_sync.verify import verify
from research.q1_sync.admission import evaluate

def fixture(run,raw_offset=.0002,canonical_offset=0.):
    source=ROOT/'reports/20261019_l1_route_decision/observed_fk.py'
    spec=importlib.util.spec_from_file_location('fixture_fk',source);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    xml=Path('C:/Users/28389/Desktop/lerobot/so101-workspace/reference/pushT-so100/chernyadev mujoco_menagerie add-so-arm100 trs_so_arm100/so_arm100_leader.xml')
    fk=mod.ObservedFK(xml)
    run.mkdir(exist_ok=True);(run/'frames').mkdir();arrays={};events=[];frames=[];checks=[];ops=[];clock=1
    def store(key,value):
        a=np.asarray(value).copy();arrays[key]=a
        return dict(key=key,sha256=array_sha(a),shape=list(a.shape),dtype=a.dtype.str)
    names=list(JOINTS)+['Fixed_Jaw','T_block','T_sign','target_mocap','T_sign_anchor','T_block_anchor','top_view','side_view']
    pool=b'';offsets={}
    for name in names:offsets[name]=len(pool);pool+=name.encode()+b'\0'
    values=dict(jnt_qposadr=np.arange(5),actuator_trnid=np.c_[np.arange(5),np.zeros(5,dtype=int)],site_bodyid=np.array([2,1]),body_pos=np.zeros((4,3)),body_quat=np.tile([1,0,0,0],(4,1)),
        body_mocapid=np.array([-1,-1,-1,0]),name_jntadr=np.array([offsets[n] for n in JOINTS]),name_actuatoradr=np.array([offsets[n] for n in JOINTS]),
        name_bodyadr=np.array([offsets[n] for n in ['Fixed_Jaw','T_block','T_sign','target_mocap']]),name_siteadr=np.array([offsets[n] for n in ['T_sign_anchor','T_block_anchor']]),
        name_camadr=np.array([offsets[n] for n in ['top_view','side_view']]),names=np.frombuffer(pool,dtype=np.uint8))
    model_arrays={k:store('model/'+k,v) for k,v in values.items()}
    (run/'compiled_model.bin').write_bytes(b'SYNTHETIC_NO_NATIVE_MODEL');modelsha=sha(run/'compiled_model.bin')
    callbacks={'get_mjcb_control':True};mapping=dict(joint_names=list(JOINTS),joint_ids=list(range(5)),qpos_addresses=list(range(5)),actuator_ids=list(range(5)),
        body_names=['Fixed_Jaw','T_block','T_sign'],body_ids=[0,1,2],site_names=['T_sign_anchor','T_block_anchor'],site_ids=[0,1],site_body_ids=[2,1],mocap_id=0,mocap_body_id=3,block_qpos_address=5)
    rng={'synthetic_state':[1,2,3]}
    for arm in ['U','S']:
        arrays[arm+'/initial_mocap']=np.array([.25,0.])
        for idx in range(7):
            key=f'{arm}/{idx}';q=np.full(5,.001*idx);velocity=np.zeros(5)
            command=arrays[arm+'/initial_mocap'] if idx==0 else (arrays[arm+'/initial_mocap']+OFFSETS[idx-1]).astype(np.float32).astype(float)
            components=dict(time_state=np.array([.1*idx]),qpos=q,qvel=velocity,act=np.empty(0),qacc_warmstart=np.zeros(5),ctrl=np.zeros(5),qfrc_applied=np.zeros(5),xfrc_applied=np.zeros((4,6)),eq_active=np.empty(0),mocap_pos=np.array([[*command,.1]]),mocap_quat=np.array([[1.,0,0,0]]),userdata=np.empty(0),plugin_state=np.empty(0))
            integration=np.concatenate([value.ravel() for value in components.values()])
            if idx:arrays[key+'/action']=(arrays[arm+'/initial_mocap']+OFFSETS[idx-1]).astype(np.float32)
            xy=fk(q[None,:])[0];raw_ee=np.r_[xy+[raw_offset,0],.1];can_ee=np.r_[xy+[canonical_offset,0],.1]
            mats=np.tile(np.eye(3).reshape(1,9),(3,1));sites=np.array([[.25,0.],[.25,0.]])
            sequence=[('copy','canonical_copy'),('clone_refresh','canonical_copy')]+([('copy','raw_copy')] if arm=='S' else [])
            for kind,role in sequence:
                prefix='operation/'+str(len(ops));op=dict(kind=kind,arm=arm,index=idx,role=role,ordinal=len(ops),start_ns=clock,end_ns=clock+1);clock+=4
                if kind=='copy':op.update(source=store(prefix+'/source',integration),copied=store(prefix+'/copied',integration),source_after=store(prefix+'/source_after',integration),source_ee=store(prefix+'/source_ee',raw_ee),copied_ee=store(prefix+'/copied_ee',raw_ee))
                else:op.update(before=store(prefix+'/before',integration),after=store(prefix+'/after',integration),before_ee=store(prefix+'/before_ee',raw_ee),after_ee=store(prefix+'/after_ee',can_ee))
                ops.append(op)
            def frame_payload(fid,path):
                ee=raw_ee if path=='raw' else can_ee
                values=dict(before_integration=integration,after_integration=integration,before_ee=ee,after_ee=ee,
                    before_body_xy=np.array([ee[:2],[.25,0],[.25,0]]),after_body_xy=np.array([ee[:2],[.25,0],[.25,0]]),
                    before_body_xmat=mats,after_body_xmat=mats,before_site_xy=sites,after_site_xy=sites)
                return dict(data_role='canonical_copy' if path=='canonical' else 'live' if arm=='U' else 'raw_copy',arrays={k:store('frame/'+fid+'/'+k,v) for k,v in values.items()})
            primary='raw' if arm=='U' else 'canonical';fids=[]
            for phase in PHASES:
                start=clock;clock+=4
                if phase in ('top_render','side_render'):
                    cam=phase.split('_')[0];fid=f'{arm}_{idx}_{primary}_{cam}';fids.append(fid)
                    pixel=np.full((224,224,3),127,dtype=np.uint8);path=run/'frames'/(fid+'.png');Image.fromarray(pixel).save(path)
                    frames.append(dict(id=fid,path=str(path.relative_to(run)),arm=arm,index=idx,camera=cam,observation_path=primary,ordinal=len(frames),start_ns=start,end_ns=start+1,sim_time=.1*idx,sha256=sha(path),pixel_sha256=array_sha(pixel),**frame_payload(fid,primary)))
                v=dict(live_integration=integration,observation_integration=integration,qpos=q,qvel=velocity,joints=q,
                    raw_ee=raw_ee,canonical_ee=can_ee,raw_body_xy=np.array([raw_ee[:2],[.25,0],[.25,0]]),canonical_body_xy=np.array([can_ee[:2],[.25,0],[.25,0]]),
                    raw_body_xmat=mats,canonical_body_xmat=mats,raw_site_xy=sites,canonical_site_xy=sites,raw_predicate_xmat=mats[:2],canonical_predicate_xmat=mats[:2])
                v.update(components)
                events.append(dict(arm=arm,index=idx,phase=phase,ordinal=len(events),start_ns=start,end_ns=start+3,sim_time=.1*idx,branch_physics=idx*50,total_physics=(idx+(0 if arm=='U' else 6))*50,
                    rng_state=rng,rng_sha256=digest(rng),model_sha256=modelsha,callbacks=callbacks,arrays={n:store(key+'/'+phase+'/'+n,value) for n,value in v.items()}))
            comparison='canonical' if arm=='U' else 'raw'
            for cam in ['top','side']:
                fid=f'{arm}_{idx}_{comparison}_{cam}';pixel=np.full((224,224,3),127,dtype=np.uint8);path=run/'frames'/(fid+'.png');Image.fromarray(pixel).save(path)
                frames.append(dict(id=fid,path=str(path.relative_to(run)),arm=arm,index=idx,camera=cam,observation_path=comparison,ordinal=len(frames),start_ns=clock,end_ns=clock+1,sim_time=.1*idx,sha256=sha(path),pixel_sha256=array_sha(pixel),**frame_payload(fid,comparison)));clock+=4
            checks.append(dict(arm=arm,index=idx,primary_frame_ids=fids,complete=True,numpy_fk_xy=xy.tolist(),raw_pre_predicate=dict(distance_m=0.,yaw_deg=0.,success=True),canonical_predicate=dict(distance_m=0.,yaw_deg=0.,success=True)))
    actual=dict(model=1,data_or_copy=22,renderer=1,reset_forward=2,controls=12,physics=600,renders=56,kinematics=14,camlight=14,teacher=0,neural=0,optimizer=0)
    c=dict(digest='synthetic-fixture-only',inputs_sha256={},robot_xml=str(xml),caps=dict(calls={**actual,'renders':64,'data_or_copy':128,'kinematics':64,'camlight':64}))
    with (run/'snapshots.npz').open('wb') as f:np.savez_compressed(f,**arrays)
    for name,value in [('events.json',events),('frames.json',frames),('checkpoints.json',checks),('operations.json',ops)]:write(run/name,value)
    write(run/'BUDGET.json',dict(status='CAPTURE_COMPLETE',contract_digest=c['digest'],actual=actual,wall_s=1))
    manifest=dict(evidence_origin='SYNTHETIC',contract_digest=c['digest'],mask=8191,state_size=len(integration),mujoco_version='3.3.7',plugin_count=0,callbacks=callbacks,mapping=mapping,
        model_arrays=model_arrays,compiled_model_sha256=modelsha,actual=actual,wall_s=1,source_sha256={},files_sha256={n:sha(run/n) for n in ['snapshots.npz','events.json','frames.json','checkpoints.json','operations.json','compiled_model.bin']})
    write(run/'Q1_RAW_MANIFEST.json',manifest)
    return c

def rewrite_raw(run,name,value):
    write(run/name,value,True);m=json.loads((run/'Q1_RAW_MANIFEST.json').read_text());m['files_sha256'][name]=sha(run/name);write(run/'Q1_RAW_MANIFEST.json',m,True)

def change_array_with_consistent_hashes(run,key,delta):
    with np.load(run/'snapshots.npz',allow_pickle=False) as z:arr={n:z[n].copy() for n in z.files}
    arr[key].flat[1]+=delta
    with (run/'snapshots.npz').open('wb') as f:np.savez_compressed(f,**arr)
    events=json.loads((run/'events.json').read_text())
    for e in events:
        for ref in e['arrays'].values():
            if ref['key']==key:ref['sha256']=array_sha(arr[key])
    rewrite_raw(run,'events.json',events)
    m=json.loads((run/'Q1_RAW_MANIFEST.json').read_text());m['files_sha256']['snapshots.npz']=sha(run/'snapshots.npz');write(run/'Q1_RAW_MANIFEST.json',m,True)

class Q1Tests(unittest.TestCase):
    def setUp(self):
        base=ROOT/'.runtime/q1_sync_fixtures';base.mkdir(parents=True,exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(dir=base);self.run=Path(self.temp.name)
        self.assertIn(base.resolve(),self.run.resolve().parents);self.c=fixture(self.run)
        self.assertEqual(verify(self.run,self.c,False)['status'],'PASS_EVIDENCE_INTEGRITY')
    def tearDown(self):
        self.assertIn((ROOT/'.runtime/q1_sync_fixtures').resolve(),self.run.resolve().parents)
        self.temp.cleanup()
    def test_full_raw_verification_fixture_never_claims_native_run(self):
        v=verify(self.run,self.c,False);self.assertEqual(v['scientific_status'],'REFRESH_PHASE_SIGNATURE_REPRODUCED');self.assertFalse(v['native_qualification_claim']);self.assertFalse(v['Q2_launch_allowed'])
    def test_mutated_chronology_rejected_even_with_new_file_hash(self):
        e=json.loads((self.run/'events.json').read_text());e[2],e[3]=e[3],e[2];rewrite_raw(self.run,'events.json',e)
        with self.assertRaises(ValueError):verify(self.run,self.c,False)
    def test_missing_event_rejected(self):
        e=json.loads((self.run/'events.json').read_text());rewrite_raw(self.run,'events.json',e[:-1])
        with self.assertRaises(ValueError):verify(self.run,self.c,False)
    def test_state_mismatch_rejected_even_with_consistent_raw_hashes(self):
        change_array_with_consistent_hashes(self.run,'U/0/pre_render/live_integration',.1)
        with self.assertRaisesRegex(ValueError,'integration/observation'):verify(self.run,self.c,False)
    def test_canonical_failure_and_nonreproduction_remain_distinct(self):
        for label,raw,can in [('CANONICAL_PARITY_FAIL',.0002,.00002),('NOT_REPRODUCED',0.,0.)]:
            p=self.run/label;c=fixture(p,raw,can)
            self.assertEqual(verify(p,c,False)['scientific_status'],label)
    def test_bad_frame_hash_rejected(self):
        p=next((self.run/'frames').glob('*.png'));p.write_bytes(p.read_bytes()+b'corruption')
        with self.assertRaises(ValueError):verify(self.run,self.c,False)
    def test_counter_conflict_rejected(self):
        b=json.loads((self.run/'BUDGET.json').read_text());b['actual']['physics']=601;write(self.run/'BUDGET.json',b,True)
        with self.assertRaises(ValueError):verify(self.run,self.c,False)
    def test_missing_refresh_log_rejected_even_if_counters_adjusted(self):
        ops=json.loads((self.run/'operations.json').read_text());ops=[o for o in ops if o['kind']!='clone_refresh'];rewrite_raw(self.run,'operations.json',ops)
        m=json.loads((self.run/'Q1_RAW_MANIFEST.json').read_text());m['actual']['kinematics']=0;m['actual']['camlight']=0;write(self.run/'Q1_RAW_MANIFEST.json',m,True)
        b=json.loads((self.run/'BUDGET.json').read_text());b['actual']=m['actual'];write(self.run/'BUDGET.json',b,True)
        with self.assertRaisesRegex(ValueError,'Fixed copy/refresh'):verify(self.run,self.c,False)
    def test_wrong_checkpoint_summary_rejected_after_rehash(self):
        checks=json.loads((self.run/'checkpoints.json').read_text());checks[0]['raw_pre_predicate']['distance_m']=.2;rewrite_raw(self.run,'checkpoints.json',checks)
        with self.assertRaisesRegex(ValueError,'Checkpoint predicate'):verify(self.run,self.c,False)
    def test_observer_derived_change_blocks_refresh_signature(self):
        key='U/0/top_scene/raw_ee';change_array_with_consistent_hashes(self.run,key,.0001)
        # Keep the stored body-origin cross-reference consistent as an actual derived update would.
        with np.load(self.run/'snapshots.npz',allow_pickle=False) as z:arr={n:z[n].copy() for n in z.files}
        bodykey='U/0/top_scene/raw_body_xy';arr[bodykey][0,1]+=.0001
        with (self.run/'snapshots.npz').open('wb') as f:np.savez_compressed(f,**arr)
        e=json.loads((self.run/'events.json').read_text());e[1]['arrays']['raw_body_xy']['sha256']=array_sha(arr[bodykey]);rewrite_raw(self.run,'events.json',e)
        m=json.loads((self.run/'Q1_RAW_MANIFEST.json').read_text());m['files_sha256']['snapshots.npz']=sha(self.run/'snapshots.npz');write(self.run/'Q1_RAW_MANIFEST.json',m,True)
        result=verify(self.run,self.c,False);self.assertEqual(result['scientific_status'],'OBSERVER_OR_PROVENANCE_FAIL');self.assertTrue(result['observer_derived_changes'])
    def test_comparison_frame_source_role_and_path_are_checked(self):
        frames=json.loads((self.run/'frames.json').read_text());frames[2]['data_role']='live';rewrite_raw(self.run,'frames.json',frames)
        with self.assertRaisesRegex(ValueError,'data role'):verify(self.run,self.c,False)
    def test_forged_frame_state_fields_rejected(self):
        f=json.loads((self.run/'frames.json').read_text());f[0]['index']=6;rewrite_raw(self.run,'frames.json',f)
        with self.assertRaises(ValueError):verify(self.run,self.c,False)
    def test_deadline_or_live_owner_blocks_acceptance(self):
        write(self.run/'DEADLINE.json',{'status':'INCOMPLETE'})
        with self.assertRaises(ValueError):verify(self.run,self.c,False)
    def test_authorization_refuses_before_any_native_import(self):
        import sys
        from research.q1_sync import worker
        with patch.object(worker,'load_contract',return_value={'digest':'x'}),patch.object(worker,'authorization',side_effect=PermissionError('no human authority')):
            with self.assertRaises(PermissionError):worker.execute()
        self.assertNotIn('mujoco',sys.modules);self.assertNotIn('torch',sys.modules)
    def test_lock_denial_does_not_consume_run_or_touch_other_owner(self):
        from research.q1_sync import worker
        from types import ModuleType
        runtime=ModuleType('spatial.runtime');runtime.check_runtime=lambda:None
        lock=self.run/'.runtime/campaign.lock';other=dict(pid=111,created=1,run='other')
        write(lock,other);target=self.run/'new_q1'
        c=dict(digest='fixture',caps=dict(free_floor_bytes=0,output_bytes=0,calls={},wall_s=180))
        with patch.object(worker,'ROOT',self.run),patch.object(worker,'RUN',target),patch.object(worker,'load_contract',return_value=c),patch.object(worker,'authorization'),patch('research.q1_sync.admission.check_admission',return_value={}),patch.dict('sys.modules',{'spatial.runtime':runtime}):
            with self.assertRaises(FileExistsError):worker.execute()
        self.assertFalse(target.exists());self.assertEqual(json.loads(lock.read_text()),other)
        records=list((self.run/'.runtime/q1_sync_diagnostic_20261019_v1').glob('INITIALIZATION_REFUSAL_*.json'))
        self.assertEqual(len(records),1);r=json.loads(records[0].read_text());self.assertFalse(r['lease_acquired']);self.assertEqual(r['native_calls'],0)
    def test_existing_run_is_preserved_and_only_new_lease_released(self):
        from research.q1_sync import worker
        from types import ModuleType
        runtime=ModuleType('spatial.runtime');runtime.check_runtime=lambda:None
        target=self.run/'existing_q1';target.mkdir();(target/'sentinel').write_text('prior evidence')
        lock=self.run/'.runtime/campaign.lock'
        c=dict(digest='fixture',caps=dict(free_floor_bytes=0,output_bytes=0,calls={},wall_s=180))
        with patch.object(worker,'ROOT',self.run),patch.object(worker,'RUN',target),patch.object(worker,'load_contract',return_value=c),patch.object(worker,'authorization'),patch('research.q1_sync.admission.check_admission',return_value={}),patch.dict('sys.modules',{'spatial.runtime':runtime}):
            with self.assertRaises(FileExistsError):worker.execute()
        self.assertFalse(lock.exists());self.assertEqual([p.name for p in target.iterdir()],['sentinel']);self.assertEqual((target/'sentinel').read_text(),'prior evidence')
        r=json.loads(next((self.run/'.runtime/q1_sync_diagnostic_20261019_v1').glob('INITIALIZATION_REFUSAL_*.json')).read_text(encoding='utf8'));self.assertTrue(r['lease_acquired']);self.assertEqual(r['native_calls'],0)
    def test_budget_reservation_before_call_and_hard_stop(self):
        clock=[0.];c={'digest':'test','caps':{'calls':{'physics':1},'wall_s':180}};b=Budget(self.run,c,lambda:clock[0]);b.charge('physics')
        with self.assertRaises(RuntimeError):b.charge('physics')
        clock[0]=180
        with self.assertRaises(RuntimeError):b.tick()
    def test_supervisor_cannot_spawn_without_authorization(self):
        from research.q1_sync import cli
        with patch.object(cli,'load_contract',return_value={'digest':'x'}),patch.object(cli,'authorization',side_effect=PermissionError('not authorized')),patch.object(cli.subprocess,'Popen') as popen:
            with self.assertRaises(PermissionError):cli.supervise()
            popen.assert_not_called()
    def test_hard_timeout_targets_only_exact_child_object(self):
        from research.q1_sync import cli
        from unittest.mock import Mock
        child=Mock(pid=12345);child.wait.side_effect=[cli.subprocess.TimeoutExpired('fixture',180),124]
        with patch.object(cli,'ROOT',self.run),patch.object(cli,'load_contract',return_value={'digest':'fixture'}),patch.object(cli,'authorization'),patch.object(cli.subprocess,'Popen',return_value=child),patch('psutil.Process') as process:
            process.return_value.create_time.return_value=1.
            result=cli.supervise()
        child.kill.assert_called_once();self.assertTrue(result['expired']);self.assertEqual(result['exit_code'],124)
    def test_fast_child_exit_retains_unqualified_supervision_identity(self):
        from research.q1_sync import cli
        from unittest.mock import Mock
        import psutil
        child=Mock(pid=12345);child.wait.return_value=1
        with patch.object(cli,'ROOT',self.run),patch.object(cli,'load_contract',return_value={'digest':'fixture'}),patch.object(cli,'authorization'),patch.object(cli.subprocess,'Popen',return_value=child),patch('psutil.Process',side_effect=psutil.NoSuchProcess(12345)):
            result=cli.supervise()
        self.assertIsNone(result['created']);self.assertEqual(result['exit_code'],1);child.kill.assert_not_called()
    def test_desktop_context_not_used_as_exclusion(self):
        self.assertIn('ADMITTED',evaluate([{'free_mib':2000,'utilization_pct':5}]*3)['status'])
        with self.assertRaises(RuntimeError):evaluate([{'free_mib':200,'utilization_pct':0}]*3)
        with self.assertRaises(RuntimeError):evaluate([{'free_mib':2000,'utilization_pct':95}]*3)

if __name__=='__main__':unittest.main()
