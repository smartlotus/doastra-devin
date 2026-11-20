"""Synthetic safe NPZ fixtures only. No native restore or model execution."""
import ast
import copy
import hashlib
import importlib
import io
import json
from pathlib import Path
import sys
import types
import unittest

import numpy as np

TASK=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(TASK/'research/ab_a_next'))
c=importlib.import_module('native_cut_archive_check')


def serving_module():
    p=TASK.parents[1]/'.runtime/ab_a_cloud/ab_a_a04_pair_20261111_002/notebook.ipynb'
    values=[]
    for cell in json.loads(p.read_bytes())['cells']:
        if cell['cell_type']!='code':continue
        for node in ast.walk(ast.parse(''.join(cell['source']))):
            if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='modules' for t in node.targets):
                values.append(ast.literal_eval(node.value))
    modules,=values;module=types.ModuleType('synthetic_serving_fixture')
    exec(compile(modules['_shared/serving.py'],'original_pure_serving.py','exec'),module.__dict__)
    return module


def fixture(serving):
    slot=dict(cut_id='a04-train-01-t007',root_id='a04-train-01',head=6101,control=7,source_id='fte6101')
    frames=[{name:np.full((224,224,3),i,dtype=np.uint8) for name in c.CAMERAS} for i in (1,2)]
    for frame in frames:frame.update({name:0.1 for name in c.JOINTS})
    _,input_sha=serving.prepare_history(*frames,previous_step=6,current_step=7)
    old=dict(plan_id='old:6',source_id='fte6101',queried_at=6,available_at=6,actions=[[.2,0.]]*6)
    new=dict(old,plan_id='new:7',queried_at=7,available_at=7)
    queue=dict(old=old,new=new,pending_old_xy=[[.2,0.]]*5)
    rng=dict(policy=np.random.default_rng(3).bit_generator.state,ambient={'synthetic':True})
    packet=dict(mjdata=np.arange(8,dtype=np.uint8),integration=np.arange(9,dtype=np.float64),
        body_pos=np.zeros((3,3),dtype=np.float64),body_quat=np.zeros((3,4),dtype=np.float64),
        pending=np.asarray(queue['pending_old_xy'],dtype=np.float32),joints=np.full((2,5),.1,dtype=np.float64))
    for name in c.CAMERAS:packet[name]=np.stack([f[name] for f in frames])
    native=dict(schema='ab-b-so100-native-cut-v1',binding=c.BINDING,step=7,horizon=1000,
        native_sha256=c.sha(packet['mjdata'].tobytes()),input_sha256=input_sha,query_rng=rng,
        env_rng=np.random.default_rng(5).bit_generator.state,counters={'controls':7,'active_queries':3})
    packet['metadata']=np.asarray(json.dumps(native))
    digest=hashlib.sha256()
    for i,t in enumerate((6,7)):
        digest.update(str(t).encode()+b':')
        for name in c.CAMERAS:digest.update(packet[name][i].tobytes())
        digest.update(np.asarray(packet['joints'][i],dtype='<f8').tobytes())
    meta=dict(cut_identity=dict(slot=slot,native_sha256='',queue_sha256=c.identity(queue),rng_sha256=c.identity(rng),source_sha256='a'*64),
        queue=queue,rng=rng,observation_sha256=digest.hexdigest(),integration_sha256=c.sha(packet['integration'].tobytes()))
    return packet,meta,slot


def encode(packet,meta):
    stream=io.BytesIO();np.savez_compressed(stream,**packet);body=stream.getvalue()
    meta['cut_identity']['native_sha256']=c.sha(body);return body


class PacketTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.serving=serving_module()

    def test_real_npz_arrays_reconstruct_both_original_hash_algorithms(self):
        packet,meta,slot=fixture(self.serving);body=encode(packet,meta)
        value=c.packet_check(body,meta,slot,self.serving)
        self.assertEqual(value['status'],'ARCHIVED_PACKET_INPUT_QUEUE_RNG_PASS')
        self.assertEqual(value['pending_lanes'],5);self.assertFalse(value['native_restore_executed'])

    def test_pixel_queue_blob_binding_and_rng_tamper_are_detected(self):
        for field in ('cam_top','pending','mjdata','binding','rng','integration'):
            packet,meta,slot=fixture(self.serving)
            if field in ('binding','rng'):
                native=json.loads(packet['metadata'].item())
                if field=='binding':native['binding']='wrong'
                else:native['query_rng']['policy']=np.random.default_rng(100).bit_generator.state
                packet['metadata']=np.asarray(json.dumps(native))
            elif field=='cam_top':packet[field][0,0,0,0]+=1
            else:packet[field].flat[0]+=1
            body=encode(packet,meta)
            with self.subTest(field=field),self.assertRaises(ValueError):c.packet_check(body,meta,slot,self.serving)

    def test_object_arrays_and_unexpected_members_refuse_without_pickle(self):
        packet,meta,_=fixture(self.serving);packet['mjdata']=np.asarray([{'never':'unpickle'}],dtype=object)
        with self.assertRaises(ValueError):c.decode(encode(packet,meta))

    def test_large_native_byte_array_is_stream_hashed_without_materializing(self):
        packet,meta,_=fixture(self.serving);packet['mjdata']=np.zeros(17*1024**2,dtype=np.uint8)
        body=encode(packet,meta);decoded=c.decode(body)
        self.assertNotIn('mjdata',decoded)
        self.assertEqual(decoded['native_blob_proof']['bytes'],17*1024**2)
        self.assertEqual(decoded['native_blob_proof']['sha256'],c.sha(packet['mjdata'].tobytes()))
        with self.assertRaises(ValueError):c.decode(body,deadline=0)
        packet,meta,_=fixture(self.serving);packet['extra']=np.arange(3)
        with self.assertRaises(ValueError):c.decode(encode(packet,meta))


if __name__=='__main__':unittest.main()
