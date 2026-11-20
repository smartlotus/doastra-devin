"""Synthetic byte/ledger/array tests only;never import or invoke MuJoCo."""
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest import mock
import zipfile

import numpy as np

from research.ab_a_next import native_reset_cpu as driver
from research.ab_a_next import native_reset_worker as worker


def wheel(package,version):
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w') as archive:
        archive.writestr(package.replace('-','_')+'-'+version+'.dist-info/METADATA','Name: '+package+'\nVersion: '+version+'\n')
    return stream.getvalue()


def fixture(ledger):
    target=np.array([.2,.03,.01],dtype=np.float64)
    data=NS(act=np.empty(0),ctrl=np.zeros(6),mocap_pos=np.zeros((1,3)),mocap_quat=np.zeros((1,4)),
        qacc_warmstart=np.zeros(12),qpos=np.zeros(13),qvel=np.zeros(12),time=76.026)
    env=NS(data=data,model=NS(body_pos=target[None,:]),sign_body=0,current_step=0)
    rows=[]
    for seed in range(104):
        qpos=np.zeros(13);qpos[6]=seed/1000.;qpos[9]=1.
        rows.append(dict(reset_seed=seed,configuration=dict(qpos=qpos.tolist(),target_body_position=target.tolist()),
            original_vector_sha256='0'*64,group='SYNTHETIC'))
    def reset(seed):
        def keyframe():data.qpos[:]=rows[seed]['configuration']['qpos']
        ledger.call('mj_resetDataKeyframe',keyframe)
        ledger.call('mj_forward',lambda:None)
        return {},{}
    env.reset=reset
    for name in ('compile_model','MjData','mj_name2id','mj_name2id'):ledger.call(name,lambda:None)
    return env,dict(rows=rows)


class NativeResetTests(unittest.TestCase):
    def setUp(self):
        # The Windows host sandbox rejects os.replace even in its temp directory.
        # Exercise ledger semantics with a synthetic snapshot publisher; Linux
        # fsync/rename atomicity is deliberately not claimed by these local tests.
        def synthetic_publish(path,value):
            Path(path).write_text(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
        self.publisher=mock.patch.object(worker,'publish',side_effect=synthetic_publish)
        self.publisher.start();self.addCleanup(self.publisher.stop)
        self.driver_publisher=mock.patch.object(driver,'publish',side_effect=synthetic_publish)
        self.driver_publisher.start();self.addCleanup(self.driver_publisher.stop)

    def test_worker_timeout_respects_both_frozen_cap_and_remaining_deadline(self):
        with mock.patch.object(driver.time,'monotonic',return_value=100.):
            self.assertEqual(driver.worker_timeout(dict(isolated_worker_seconds=90),300.),90)
            self.assertEqual(driver.worker_timeout(dict(isolated_worker_seconds=90),140.),40.)
            self.assertEqual(driver.worker_timeout({},300.),90)
            with self.assertRaises(ValueError):driver.worker_timeout(dict(isolated_worker_seconds=0),300.)
            with self.assertRaises(ValueError):driver.worker_timeout({},99.)

    def test_failed_call_is_charged_before_invocation_and_not_completed(self):
        with tempfile.TemporaryDirectory() as folder:
            ledger=worker.CallLedger(folder,time.monotonic()+30)
            def failure():
                snapshot=json.loads((Path(folder)/'NATIVE_RESET_PROGRESS.json').read_bytes())
                self.assertEqual((snapshot['native_calls'],snapshot['native_api_completed']),(1,0))
                raise RuntimeError('synthetic native failure')
            with self.assertRaises(RuntimeError):ledger.call('compile_model',failure)
            ledger.fail(RuntimeError('synthetic native failure'))
            snapshot=json.loads((Path(folder)/'NATIVE_RESET_PROGRESS.json').read_bytes())
            self.assertEqual(snapshot['attempted_incomplete_calls'],1)
            self.assertEqual(snapshot['method_counts']['compile_model'],dict(attempted=1,completed=0))
            self.assertEqual(json.loads((Path(folder)/'NATIVE_RESET_RECORDS.json').read_bytes())['rows'],[])

    def test_all104_once_exact212_calls_and_descriptive_hash_mismatch(self):
        with tempfile.TemporaryDirectory() as folder:
            ledger=worker.CallLedger(folder,time.monotonic()+30);env,table=fixture(ledger)
            result=worker.qualify(env,table,np,ledger)
            self.assertEqual(result['status'],'NATIVE_RESET_RETAINED_HOME_CONFIGURATIONS_QUALIFIED')
            self.assertEqual((result['native_calls'],result['native_api_completed']),(212,212))
            self.assertEqual((result['count'],result['original_reset_completed'],result['full_state_digest_equal_count']),(104,104,0))
            self.assertEqual(result['method_counts'],{k:dict(attempted=v,completed=v) for k,v in worker.EXPECTED.items()})
            self.assertEqual(result['max_abs_error'],0.)
            self.assertEqual(set(p.name for p in Path(folder).iterdir()),{'NATIVE_RESET_PROGRESS.json','NATIVE_RESET_RECORDS.json'})
            for key in ('model_loads','policy_queries','optimizer_updates','new_Y_labels','physics_steps','mj_step','renders'):
                self.assertEqual(result[key],0)

    def test_mismatch_preserves_offending_row_and_stops_without_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            ledger=worker.CallLedger(folder,time.monotonic()+30);env,table=fixture(ledger)
            original=env.reset
            def changed(seed):
                result=original(seed)
                if seed==2:env.data.qpos[0]=1e-9
                return result
            env.reset=changed
            with self.assertRaises(ValueError):worker.qualify(env,table,np,ledger)
            ledger.fail(ValueError('synthetic mismatch'))
            progress=json.loads((Path(folder)/'NATIVE_RESET_PROGRESS.json').read_bytes())
            records=json.loads((Path(folder)/'NATIVE_RESET_RECORDS.json').read_bytes())['rows']
            self.assertEqual((progress['native_calls'],progress['native_api_completed']),(10,10))
            self.assertEqual((progress['rows_completed'],progress['matched_rows']),(3,2))
            self.assertFalse(records[-1]['configuration_matches'])
            self.assertEqual(progress['current_seed'],2)

    def test_duplicate_seed_and_deadline_do_not_create_native_calls(self):
        with tempfile.TemporaryDirectory() as folder:
            ledger=worker.CallLedger(folder,time.monotonic()+30);env,table=fixture(ledger)
            table['rows'][-1]['reset_seed']=0
            with self.assertRaises(ValueError):worker.qualify(env,table,np,ledger)
            self.assertEqual(ledger.value['native_calls'],4)
            ledger.deadline=time.monotonic()-1
            with self.assertRaises(ValueError):ledger.call('mj_forward',lambda:None)
            self.assertEqual(ledger.value['native_calls'],4)

    def test_method_caps_refuse_extra_charge(self):
        with tempfile.TemporaryDirectory() as folder:
            ledger=worker.CallLedger(folder,time.monotonic()+30)
            ledger.call('compile_model',lambda:None)
            with self.assertRaises(ValueError):ledger.call('compile_model',lambda:None)
            self.assertEqual((ledger.value['native_calls'],ledger.value['native_api_completed']),(1,1))

    def test_reentry_refuses_to_overwrite_existing_attempt(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'NATIVE_RESET_PROGRESS.json';path.write_bytes(b'original-attempt')
            with self.assertRaises(ValueError):driver.run(Path(folder),{},time.monotonic()+30)
            self.assertEqual(path.read_bytes(),b'original-attempt')

    def test_driver_timeout_preserves_worker_attempts_and_committed_records(self):
        with tempfile.TemporaryDirectory() as folder:
            ledger=worker.CallLedger(folder,time.monotonic()+30)
            ledger.call('compile_model',lambda:None)
            def interrupted():raise RuntimeError('synthetic in-flight call')
            with self.assertRaises(RuntimeError):ledger.call('MjData',interrupted)
            result=driver.failure_summary(folder,TimeoutError('synthetic timeout'),'isolated_worker',time.monotonic())
            self.assertEqual((result['native_calls'],result['native_api_completed']),(2,1))
            self.assertEqual(result['attempted_incomplete_calls'],1)
            self.assertTrue(result['worker_may_have_been_interrupted'])
            self.assertEqual(result['status'],'NATIVE_RESET_FAILED_OR_PARTIAL')
            self.assertEqual(json.loads((Path(folder)/'NATIVE_RESET_RECORDS.json').read_bytes())['rows'],[])

    def test_packet_verifies_all_bytes_extracts_only_environment(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);path=root/'packet.tar';out=root/'scene';out.mkdir()
            files={'environment/model/human_env.xml':b'<mujoco/>','environment/src/env_gym_ee.py':b'FROZEN SOURCE',
                'unneeded/old.npy':b'original-bytes'}
            with tarfile.open(path,'w') as archive:
                for name,body in files.items():
                    entry=tarfile.TarInfo(name);entry.size=len(body);archive.addfile(entry,io.BytesIO(body))
            pin=dict(bytes=path.stat().st_size,sha256=driver.sha(path.read_bytes()))
            indexed={n:dict(bytes=len(b),sha256=driver.sha(b)) for n,b in files.items()}
            manifest=json.dumps(dict(packet=pin,files=indexed)).encode();mpin=dict(bytes=len(manifest),sha256=driver.sha(manifest))
            scene,inventory=driver.stage_packet(path,pin,manifest,mpin,out,
                dict(scene_xml='<mujoco/>',PushT_source='FROZEN SOURCE'),time.monotonic()+30)
            self.assertEqual(len(inventory),3);self.assertEqual(scene.read_bytes(),b'<mujoco/>')
            self.assertFalse((out/'unneeded').exists())
            indexed['unneeded/old.npy']['sha256']='0'*64
            altered=json.dumps(dict(packet=pin,files=indexed)).encode();alteredpin=dict(bytes=len(altered),sha256=driver.sha(altered))
            second=root/'second';second.mkdir()
            with self.assertRaises(ValueError):driver.stage_packet(path,pin,altered,alteredpin,second,
                dict(scene_xml='<mujoco/>',PushT_source='FROZEN SOURCE'),time.monotonic()+30)

    def test_wheels_reject_escape_symlink_and_collision_before_extracting(self):
        for name,mode in (('../escape',0),('pkg/link',0o120777)):
            stream=io.BytesIO()
            with zipfile.ZipFile(stream,'w') as archive:
                info=zipfile.ZipInfo(name);info.external_attr=mode<<16;archive.writestr(info,b'unsafe')
            with tempfile.TemporaryDirectory() as folder:
                with self.assertRaises(ValueError):driver.unpack_wheel(stream.getvalue(),Path(folder),time.monotonic()+30)
                self.assertEqual(list(Path(folder).iterdir()),[])
        body=wheel('synthetic','1')
        with tempfile.TemporaryDirectory() as folder:
            driver.unpack_wheel(body,Path(folder),time.monotonic()+30)
            with self.assertRaises(ValueError):driver.unpack_wheel(body,Path(folder),time.monotonic()+30)

    def test_wheel_selection_keeps_training_fsspec_and_accepted_numpy(self):
        versions={p:'1' for p in driver.PACKAGES};versions.update(numpy='2.2.6',mujoco='3.3.7',fsspec='2026.2.0')
        base_lock=''.join(p+'=='+v+'\n' for p,v in versions.items())
        training={p+'-'+v+'.whl':wheel(p,v) for p,v in versions.items()};training['lock']=base_lock.encode()
        native_lock='mujoco==3.3.7\nnumpy==2.2.6\nfsspec==999\n'
        native={'requirements.lock':native_lock.encode(),'mujoco-3.3.7.whl':wheel('mujoco','3.3.7'),
            'numpy-2.2.6.whl':wheel('numpy','2.2.6'),'fsspec-999.whl':wheel('fsspec','999')}
        numpy=native['numpy-2.2.6.whl']
        witness=dict(training_lock=base_lock,native_lock=native_lock,derived_native_lock='mujoco==3.3.7\nnumpy==2.2.6\n',
            selected=dict(numpy=dict(version='2.2.6',bytes=len(numpy),sha256=driver.sha(numpy))))
        selected,inventory=driver.select_wheels(training,native,witness,time.monotonic()+30)
        self.assertEqual(len(selected),10)
        self.assertEqual(next(r for r in inventory if r['package']=='fsspec')['origin'],'training')
        witness['derived_native_lock']='mujoco==3.3.8\nnumpy==2.2.6\n'
        with self.assertRaises(ValueError):driver.select_wheels(training,native,witness,time.monotonic()+30)

    def test_cp313_absent_importlib_resources_backport_is_not_required(self):
        # Cloud001 showed that neither frozen lock declares this backport.
        versions={p:'1' for p in driver.PACKAGES if p!='importlib-resources'}
        versions.update(numpy='2.2.6',mujoco='3.3.7',fsspec='2026.2.0')
        def inputs():
            text=''.join(p+'=='+v+'\n' for p,v in versions.items())
            values={p+'-'+v+'.whl':wheel(p,v) for p,v in versions.items()};values['lock']=text.encode()
            return text,values
        base,training=inputs();native_lock='mujoco==3.3.7\nnumpy==2.2.6\n'
        native={'requirements.lock':native_lock.encode(),'mujoco-3.3.7.whl':wheel('mujoco','3.3.7'),'numpy-2.2.6.whl':wheel('numpy','2.2.6')}
        numpy=native['numpy-2.2.6.whl']
        witness=dict(training_lock=base,native_lock=native_lock,derived_native_lock=native_lock,
            selected=dict(numpy=dict(version='2.2.6',bytes=len(numpy),sha256=driver.sha(numpy))))
        selected,_=driver.select_wheels(training,native,witness,time.monotonic()+30)
        self.assertEqual(len(selected),9);self.assertNotIn('importlib-resources',selected)
        del versions['glfw'];base,training=inputs();witness['training_lock']=base
        with self.assertRaises(ValueError):driver.select_wheels(training,native,witness,time.monotonic()+30)


if __name__=='__main__':unittest.main()
