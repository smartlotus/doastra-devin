"""Scoped local counterexamples and real portable reader IO; never a real dataset."""
from pathlib import Path
import copy,hashlib,importlib.util,json,os,sys,time
from types import SimpleNamespace
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from research.pusht_dataset192_cloud_20261022 import host
from research.pusht_dataset192_cloud_20261022.common import read,write,sha,copy_evidence

def main():
    import numpy as np
    report=ROOT/'reports/pusht_dataset192_cloud_20261022';work=report/('qualification_'+str(time.time_ns()));work.mkdir()
    cold=report/'package003/independent_source_root/source'
    package=cold/'research/pusht_act_pool_20261021/portable_unit'
    spec=importlib.util.spec_from_file_location('data192_cold_reader',package/'__init__.py',submodule_search_locations=[str(package)])
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    reader=importlib.import_module('data192_cold_reader.dataset_adapter')
    if not Path(reader.__file__).resolve().is_relative_to(cold):raise ValueError('Reader must load from independently unpacked package')
    data=work/'array_fixture';data.mkdir();rgb=np.arange(2*224*224*3,dtype=np.uint8).reshape(2,224,224,3)
    arrays=dict(cam_top=rgb,cam_side=rgb.copy(),joint_state=np.array([[1.,2.,3.,4.,5.],[999.,999.,999.,999.,999.]],np.float32),action_xy=np.array([[.2,.4]],np.float32))
    for key,value in arrays.items():np.save(data/(key+'.npy'),value,allow_pickle=False)
    m=dict(fixture_only=True,episodes=[dict(id='fixture_not_real_episode',steps=1,arrays={k:k+'.npy' for k in arrays})],
           data={'small_episode_ids':['fixture_not_real_episode']},stats=dict(state=dict(mean=[1.,2.,3.,4.,5.],std=[1e-6]*5),
           action=dict(mean=arrays['action_xy'][0].astype(np.float64).tolist(),std=[1e-6]*2),images=dict(mean=[.485,.456,.406],std=[.229,.224,.225])))
    relocated=work/'actual_relocated_fixture';os.rename(data,relocated)
    reader.check_stats(relocated,m);batch=reader.Dataset(relocated,m,['fixture_not_real_episode']).batch_numpy([(0,0)])
    if batch['action'].shape!=(1,16,2) or batch['action_is_pad'].sum()!=15:raise ValueError('Actual reader mask differs')
    bad=copy.deepcopy(m);bad['stats']['state']['mean'][0]+=1
    try:reader.check_stats(relocated,bad)
    except ValueError:pass
    else:raise AssertionError('Wrong statistics accepted')
    source=work/'copy_source';target=work/'copy_target';source.mkdir();target.mkdir();(source/'x').write_bytes(b'A');(target/'x').write_bytes(b'B')
    try:copy_evidence(source,target)
    except ValueError:pass
    else:raise AssertionError('Conflicting evidence overwritten')
    run=work/'host_run';run.mkdir();private=work/'host_private';private.mkdir();access=private/'ACCESS_SYNTHETIC.json'
    write(access,dict(access_token='SYNTHETIC',expires_at_epoch=time.time()+3600,scopes=[]))
    b=dict(alias='FIXTURE',source_packet_path='reports/pusht_dataset192_cloud_20261022/package003/SOURCE_PACKET.tar',
           source_packet_sha256=sha(report/'package003/SOURCE_PACKET.tar'),bootstrap={'common.py':'research/pusht_dataset192_cloud_20261022/common.py'},access_path=str(access))
    inputs=dict(pool_contract_id='POOL_FIXTURE',collection_contract_id='COLLECTION_FIXTURE');owned=dict(endpoint='FIXTURE_ENDPOINT',notebook_uuid='FIXTURE_UUID')
    objects={};calls=[];sequence=[];body=b'SYNTHETIC_ARTIFACT_NOT_DATASET'
    class Contents:
        def upload(self,p,dest):objects[dest]=Path(p).read_bytes()
        def download(self,p,target):
            if p not in objects:raise FileNotFoundError(p)
            Path(target).write_bytes(objects[p])
    class Runtime:
        def execute_code(self,code,timeout=60):
            calls.append(code)
            if len(calls)==2:
                base='/content/data192_FIXTURE_UUID';cfg=json.loads(objects[base+'/JOB_CONFIG.json'])
                receipt=dict(status='PASS_FULL192_AUDIT_PORTABLE96_BASE24_STATS',selected=96,base=24,registered=192,**inputs)
                final=dict(status='DATA192_PORTABLE_PROVIDER_COMMITTED',raw_archives_verified=96,
                    compute_result=dict(status='REAL_EXPORTED_DATA_RELOCATED_READER_STATS_SOURCE_PASS',receipt=receipt,relocated_reader_episodes=96,first_and_last_anchors_checked=192),
                    actual_native_calls=0,actual_model_calls=0,actual_training_updates=0,remote_boot_id='BOOT',artifact=dict(file_id='SYNTHETIC',sha256=hashlib.sha256(body).hexdigest(),bytes=len(body),tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK'),**cfg)
                ended=dict(child=dict(pid=1,start_ticks=2,boot_id='BOOT'),exit_code=0,stdout_closed=True)
                objects[base+'/FINAL.json']=json.dumps(final).encode();objects[base+'/JOB_EXIT.json']=json.dumps(ended).encode();objects[base+'/STATE.json']=b'{"stage":"CLOSED"}'
                raise ConnectionError('Synthetic dispatch reply lost')
            return []
        def stop(self):pass
    class Drive:
        def verify_bytes(self,file_id,digest,size):
            if sequence!=['RELEASE'] or digest!=hashlib.sha256(body).hexdigest() or size!=len(body):raise AssertionError('Readback order/hash differs')
            sequence.append('FULL_READBACK');return size
    adapters=SimpleNamespace(contents=lambda _:Contents(),runtime=lambda _:Runtime(),store=SimpleNamespace(get=lambda _:SimpleNamespace(endpoint=owned['endpoint'])),drive=Drive(),wait=lambda _:None)
    def released(*args):sequence.append('RELEASE');return dict(status='RELEASE_CONFIRMED',**owned)
    with patch.object(host,'acquire',lambda *a:owned),patch.object(host,'closeout',released):
        host.execute(b,inputs,inputs,None,None,run,private,None,None,adapters,'FIXTURE_BINDING','FIXTURE_TICKET')
    if len(calls)!=2 or sequence!=['RELEASE','FULL_READBACK']:raise AssertionError('Unexpected dispatch/release behavior')
    proof=dict(status='LOCAL_REAL_READER_AND_HOST_PROTOCOL_PASS_NOT_DATA192_ARRAY_EXPORT',reader_from_cold_source=True,
        real_relocated_numpy_arrays_and_stats=True,terminal_observation_excluded_from_stats=True,wrong_stats_refused=True,
        conflicting_evidence_refused=True,dispatch_reply_loss_no_replay=True,exact_release_before_independent_full_readback=True,
        actual_exported_REAL192_arrays=False,Google=0,VM=0,model=0,native=0)
    write(report/'LOCAL_VERIFICATION.json',proof);print(json.dumps(proof))

if __name__=='__main__':main()
