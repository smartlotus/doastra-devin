"""Independent full40-worker archive fixture;all physical records are synthetic.

Exercises actual validator and safe NPZ parser without models or native calls.
This deliberately fabricated archive is never a provider/native success receipt.
"""
import ast
import base64
import copy
import gzip
import hashlib
import importlib
import io
import json
import lzma
from pathlib import Path
import sys
import tarfile
import tempfile
import time
from types import SimpleNamespace
import unittest

import numpy as np

TASK=Path(__file__).resolve().parents[2];sys.path.insert(0,str(TASK/'research/ab_a_next'))
v=importlib.import_module('native_artifact_validate');q=v.q;p=v.p
transfer=importlib.import_module('native_ci_transfer')
base=transfer.load_base(TASK.parents[1]/'.runtime/ab_a_native_env/research/ab_a/a02_ci_transfer.py')
RUN='ab_a_next_a2_native_20990101_999'


def encode(value):return (json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()


def fixture():
    original=json.loads((TASK/'plans/20261112_ab_a_next/native_qualification_002/SPEC.json').read_bytes())
    code=''.join(json.loads((TASK/'plans/20261112_ab_a_next/native_qualification_002/notebook.ipynb').read_bytes())['cells'][0]['source'])
    node,=[n for n in ast.walk(ast.parse(code)) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='bundle' for t in n.targets)]
    bundle=base64.b64decode(node.value.args[0].value)
    spec=copy.deepcopy(original);spec['run_id']=RUN;members={spec['source_bundle']['name']:bundle};root='/kaggle/working/'+RUN
    cuts={};spec['source_admission']['cuts']=[]
    for i,head in enumerate((6101,6102)):
        cut=copy.deepcopy(spec['qualification']['historical_cut_inputs'][i]);slot=dict(cut,order=2*i)
        old=dict(plan_id='original:6',source_id=cut['source_id'],queried_at=6,available_at=6,actions=[[.14,0.]]*6)
        new=dict(plan_id='shared:7',source_id=cut['source_id'],queried_at=7,available_at=7,actions=[[.24,0.]]*6)
        queue=dict(old=old,new=new,pending_old_xy=old['actions'][1:]);rng=dict(ambient={'fixture':'only'},policy=np.random.default_rng(head).bit_generator.state)
        native=b'NOT_A_REAL_NATIVE_SOURCE_'+str(head).encode();ci=dict(slot=slot,native_sha256=v.sha(native),queue_sha256=p.identity(queue),rng_sha256=p.identity(rng),source_sha256=spec['source_hashes'][str(head)])
        meta=dict(cut_identity=ci,queue=queue,rng=rng,features=[.1]*10+[.18,0.]+[0.]*40)
        name='CUT_'+cut['cut_id'];metadata=encode(meta)
        pins={k:dict(name=name+ext,bytes=len(b),sha256=v.sha(b)) for k,ext,b in [('metadata','.json',metadata),('native','.npz',native)]}
        spec['source_admission']['cuts'].append(dict(cut,source_sha256=ci['source_sha256'],**pins))
        members['historical_inputs/'+name+'.json']=metadata;members['historical_inputs/'+name+'.npz']=native;cuts[cut['cut_id']]=meta
    spec.pop('binding');spec['binding']=v.identity(spec);members['ATTEMPT.json']=encode(spec)
    budget=SimpleNamespace(value={'pending':None},counts=dict(controls=0,physics_steps=0,resets=0,renders=0,restores=0,
        active_queries=0,shadow_queries=0,optimizer_updates=0,capture_controls=0,branch_controls=0))
    process_proofs=[];identities={};worker_index=[0]
    def worker(unit,*,stage,budget,receipt):
        meta=cuts[unit['cut']['cut_id']];case=f"cases/unit_{unit['order']:03d}";segment=f"workers/unit_{unit['order']:03d}_{stage}"
        worker_index[0]+=1;pid=worker_index[0]
        os_id=dict(pid=pid,creation_time=1000.+pid,os_creation_identity='SYNTHETIC:'+str(pid),executable='/fixture/python')
        ident=dict(os_id,evidence=root+'/'+segment,source_sha256=spec['modules']['native_qualification_worker.py'])
        identities[segment]=ident
        def plan(key):
            x=dict(meta['queue'][key]);x['actions']=tuple(tuple(a) for a in x['actions']);return p.Plan(**x)
        schedule=p.build_schedule(run_id=RUN,expected_source_id=unit['cut']['source_id'],cut=7,old=plan('old'),new=plan('new'),
            arm=unit['arm'],shared_post_query_rng_sha256=meta['cut_identity']['rng_sha256'],previous=p.PreviousAction(unit['cut']['source_id'],6,(.18,0.)),native_previous_action_allowed=True)
        continuation=dict(plan_id=unit['cut']['cut_id']+'_'+unit['arm']+':13',source_id=unit['cut']['source_id'],queried_at=13,available_at=13,actions=[[.3,0.]]*6)
        rows=[]
        for offset in range(12):
            if offset==6:rows.append(dict(kind='query',plan=continuation,nonce=123,feature_sha256='d'*64,raw_model_input_sha256='e'*64,observation_sha256='f'*64))
            action=schedule.entries[offset].action if offset<6 else (.3,0.)
            rows.append(dict(kind='control',control=7+offset,action=np.asarray(action,dtype=np.float32).astype(float).tolist(),
                observation_sha256='a'*64,integration_sha256='b'*64,terminated=False,truncated=False,
                truth_before={'control':7+offset},truth_after={'control':8+offset}))
        counts_before=dict(budget.counts)
        if unit['mode']=='CONTINUOUS':selected=rows;controls=12;queries=1;status='QUALIFICATION_PREFIX_COMPLETE';committed=12
        elif stage=='start':
            stop=3 if unit['mode']=='STOP_AFTER_3' else 7;selected=rows[:stop];controls=3 if stop==3 else 6;queries=int(stop==7);status='PAUSED';committed=controls
        else:
            stop=3 if unit['mode']=='STOP_AFTER_3' else 7;selected=rows[stop:];controls=9 if stop==3 else 6;queries=int(stop==3);status='QUALIFICATION_PREFIX_COMPLETE';committed=12
        delta={k:0 for k in budget.counts};delta.update(controls=controls,branch_controls=controls,physics_steps=50*controls,renders=controls+1,restores=1,active_queries=queries)
        for key,n in delta.items():budget.counts[key]+=n
        cp=None
        if status=='PAUSED':
            control=7+committed;start=7 if committed==3 else 13
            actions=[entry.action for entry in schedule.entries] if start==7 else continuation['actions'];offset=control-start
            native_meta=dict(schema='ab-b-so100-native-cut-v1',binding=spec['binding'],step=control,horizon=1000,
                native_sha256=v.sha(b'opaque-fixture-blob'),query_rng=meta['rng'],counters=dict(budget.counts),input_sha256='temporary')
            cameras={name:np.zeros((2,224,224,3),dtype=np.uint8) for name in ('cam_top','cam_side')};joints=np.zeros((2,5),dtype=np.float64)
            digest=hashlib.sha256(b'ab-b-so100-history-v1\0'+f'{control-1},{control}\0'.encode())
            for i in range(2):digest.update(hashlib.sha256(cameras['cam_top'][i].tobytes()+cameras['cam_side'][i].tobytes()+joints[i].tobytes()).digest())
            native_meta['input_sha256']=digest.hexdigest()
            packet=dict(metadata=np.asarray(json.dumps(native_meta)),mjdata=np.frombuffer(b'opaque-fixture-blob',dtype=np.uint8),
                integration=np.arange(10,dtype=np.float64),body_pos=np.zeros((2,3),dtype=np.float64),body_quat=np.zeros((2,4),dtype=np.float64),
                pending=np.asarray(actions[offset:],dtype=np.float32).reshape((-1,2)),joints=joints,**cameras)
            buffer=io.BytesIO();np.savez_compressed(buffer,**packet);body=buffer.getvalue();parsed=v.checkpoint_packet(body)
            prefix=case+'/checkpoint_start/';members[prefix+'NATIVE_STATE.npz']=body
            proof=dict(schema='ab-a-next-native-checkpoint-v2',run_id=RUN,binding=spec['binding'],cut_identity=meta['cut_identity'],
                schedule_digest=schedule.digest,budget_counts=dict(budget.counts),next_absolute_control=control,
                input_sha256=native_meta['input_sha256'],observation_sha256=parsed['observation_sha256'],integration_sha256=parsed['integration_sha256'],
                pending_sha256=parsed['pending_sha256'],query_rng_sha256=v.identity(meta['rng']),
                checkpoint=dict(name='NATIVE_STATE.npz',bytes=len(body),sha256=v.sha(body)))
            members[prefix+'COMPLETE.json']=encode(proof);cp=dict(path=root+'/'+prefix+'COMPLETE.json',bytes=len(members[prefix+'COMPLETE.json']),sha256=v.sha(members[prefix+'COMPLETE.json']))
        terminal=dict(kind='terminal',run_id=RUN,arm=unit['arm'],status=status,committed_controls=committed,
            schedule_digest=schedule.digest,branch_costs=delta,cumulative_counts=dict(budget.counts),pending_budget_operation=None,
            checkpoint_receipt=cp,policy_rng_sha256='1'*64,ambient_rng_sha256='2'*64)
        selected=copy.deepcopy(selected)+[terminal];journal=case+'/'+stage+'.jsonl.gz';members[journal]=gzip.compress(b''.join(encode(row) for row in selected),mtime=0)
        response=dict(terminal=terminal,checkpoint_receipt=cp,budget_counts=dict(budget.counts),journal=dict(path=root+'/'+journal,bytes=len(members[journal]),sha256=v.sha(members[journal])))
        child_spec=dict(spec,**unit['qualification_spec']);payload=dict(spec=child_spec,unit=unit,stage=stage,receipt=receipt,counts_before=counts_before)
        request=dict(payload=payload,driver_sha256=spec['modules']['qualification_process.py'],source_sha256=ident['source_sha256'])
        members[segment+'/REQUEST.json']=encode(request);ready=dict(identity=ident,request_sha256=v.sha(members[segment+'/REQUEST.json']),driver_sha256=request['driver_sha256'])
        members[segment+'/READY.json']=encode(ready);members[segment+'/OS_VERIFIED.json']=encode(dict(status='OS_PROCESS_SOURCE_VERIFIED',ready=ready,actual_os_identity=os_id))
        members[segment+'/RETURN.json']=encode(dict(os_identity=os_id,returncode=0,forced_exit=False));members[segment+'/RENDERER.json']=encode(dict(vendor='NVIDIA synthetic fixture'))
        members[segment+'/RESULT.json']=encode(dict(status='CHILD_RETURNED',identity=ident,request_sha256=ready['request_sha256'],payload=response))
        process_proofs.append(dict(directory=segment,gate_sha256=v.sha(members[segment+'/OS_VERIFIED.json']),return_sha256=v.sha(members[segment+'/RETURN.json']),identity=ident))
        return dict(identity=ident,terminal=terminal,checkpoint_receipt=cp,budget_counts=dict(budget.counts),records=selected)
    result=q.run(spec['qualification'],budget=budget,worker_run=worker,source_sha256=spec['modules']['native_qualification_worker.py'])
    assert result['failed_order'] is None,result
    result.update(run_id=RUN,binding=spec['binding'],status='NATIVE_ENGINEERING_REPLAY_COMPUTED',actual_cloud_driver_complete=True,
        native_execution_comparison_pass=True,process_proofs=process_proofs,active_seconds=1.,cloud_failure=None,optimizer_updates=0)
    members[v.RESULT]=encode(result);members['BUDGET.json']=encode(dict(run_id=RUN,binding=spec['binding'],pending=None,counts=dict(budget.counts)))
    return spec,members


def archive(root,spec,members):
    path=root/'fixture.tar.gz'
    with tarfile.open(path,'w:gz') as target:
        for name,body in members.items():
            info=tarfile.TarInfo(name);info.size=len(body);target.addfile(info,io.BytesIO(body))
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    proof=dict(name=f'doastra_{RUN}_{digest[:16]}.tar.gz',bytes=path.stat().st_size,sha256=digest,
        files=[dict(name=n,bytes=len(b),sha256=v.sha(b)) for n,b in members.items()])
    return path,proof


class NativeArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.spec,cls.members=fixture()
    def temp(self):
        local=TASK/'.ops/local';local.mkdir(exist_ok=True,parents=True)
        return tempfile.TemporaryDirectory(prefix='native-archive-fixture-',dir=local)
    def test_full40_worker16_checkpoint_288_control_archive_recomputed(self):
        with self.temp() as directory:
            path,proof=archive(Path(directory),self.spec,self.members);audit=v.audit_archive(path,proof,self.spec)
            self.assertEqual(audit['status'],'NATIVE_ARCHIVE_EXECUTION_RECOMPUTED_PASS');self.assertEqual(audit['OS_verified_workers'],40)
            self.assertEqual(audit['complete_checkpoints'],16);self.assertFalse(audit['native_qualified'])
    def test_rehashed_false_OS_gate_count_drift_and_native_checkpoint_input_refused(self):
        for target in ('workers/unit_001_resume/OS_VERIFIED.json','BUDGET.json','cases/unit_001/checkpoint_start/COMPLETE.json'):
            members=dict(self.members);value=json.loads(members[target])
            if target.endswith('OS_VERIFIED.json'):value['actual_os_identity']['pid']+=100
            elif target=='BUDGET.json':value['counts']['active_queries']-=1
            else:value['observation_sha256']='0'*64
            members[target]=encode(value)
            with self.subTest(target=target),self.temp() as directory:
                path,proof=archive(Path(directory),self.spec,members)
                with self.assertRaises(ValueError):v.audit_archive(path,proof,self.spec)
    def test_safe_packet_refuses_object_header_and_detects_pixel_tamper(self):
        key='cases/unit_001/checkpoint_start/NATIVE_STATE.npz';body=self.members[key]
        with np.load(io.BytesIO(body),allow_pickle=False) as packet:fields={k:packet[k] for k in packet.files}
        for change in ('object','pixel'):
            bad=copy.deepcopy(fields)
            if change=='object':bad['metadata']=np.asarray([{'never':'unpickle'}],dtype=object)
            else:bad['cam_top'][0,0,0,0]=1
            stream=io.BytesIO();np.savez_compressed(stream,**bad)
            with self.subTest(change=change),self.assertRaises(ValueError):v.checkpoint_packet(stream.getvalue())
    def test_transfer_identity_and_session_guards_preserve_manifest_without_alias(self):
        with self.temp() as directory:
            _,proof=archive(Path(directory),self.spec,self.members);pin=next(r for r in proof['files'] if r['name']==v.RESULT)
            value=dict(source_url='https://www.kaggle.com/fixture',upload_url='https://www.googleapis.com/upload/drive/v3/files?upload_id=fixture',
                drive_access_token='synthetic-token-only-for-tests',drive_expiry_epoch=time.time()+3600,archive=proof,
                folder_id='1XWBGBjWPqo_SyZlBAwtydT64SkxUn4am',drive_file_id='synthetic_object_123',run_id=RUN,expected_spec=self.spec,
                prep=dict(ref='lotus30/doastra-ab-a-next-a2-native-20990101-999',kernel_id=123,version=1,provider_status='COMPLETE',
                    source_sha256='c'*64,run_id=RUN,automatic_replay=False,compact_names=[v.RESULT],archive={k:proof[k] for k in ('name','bytes','sha256')}),compact_results=[pin])
            self.assertEqual(transfer.parse_spec(json.dumps(value),base)['run_id'],RUN)
            for field,bad in [('run_id','ab_a_a04_pair_20990101_999'),('upload_url','https://example.com/upload'),('folder_id','wrong_folder_123')]:
                changed=copy.deepcopy(value);changed[field]=bad
                with self.subTest(field=field),self.assertRaises(Exception):transfer.parse_spec(json.dumps(changed),base)


if __name__=='__main__':unittest.main()
