"""Full-field synthetic codec fixtures, never actual native/model qualification."""
from dataclasses import dataclass
import copy
import hashlib
import importlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest

import numpy as np


sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'research/ab_a_next'))
c=importlib.import_module('native_checkpoint')


@dataclass
class Plan:
    plan_id:str
    queried_at:int
    available_at:int
    actions:tuple
    source_id:str


class Budget:
    def __init__(self,counts):self.counts=dict(counts);self.completed_count=0
    def guard(self):pass
    def reserve(self,label,**counts):
        for k,v in counts.items():self.counts[k]+=v
    def completed(self):self.completed_count+=1


class FakeNative:
    PlanSpec=Plan
    def __init__(self):self.ambient=None
    def restore_rng(self,value):self.ambient=value
    def window(self,history,control):
        return NS(previous=NS(model_observation=lambda:history[0]),current=NS(control=control,model_observation=lambda:history[1]),
                  observation_sha256='obs-'+str(control))


class FakeCodec:
    def __init__(self):self.fail_save=False;self.restore_calls=0;self.last_pending=None
    def integration(self,env,mj):return np.asarray([env.control,env.extra],dtype=np.float64)
    def capture(self,env,mj,history,pending,*,binding,query_rng,counters):
        self.last_pending=pending.copy()
        meta=dict(binding=binding,step=env.control,input_sha256='serving-input-'+str(env.control),query_rng=query_rng,counters=counters)
        return dict(metadata=np.asarray(json.dumps(meta)),integration=self.integration(env,mj),pending=pending.copy(),
                    history=np.asarray(json.dumps(history)))
    def save(self,path,packet,*,max_bytes):
        if self.fail_save:
            path.with_suffix('.tmp').write_bytes(b'incomplete');raise RuntimeError('synthetic save interruption')
        with path.open('xb') as stream:np.savez_compressed(stream,**packet)
        if path.stat().st_size>max_bytes:raise ValueError('size cap')
        return c.file_sha(path)
    def load(self,path,expected_sha256):
        if c.file_sha(path)!=expected_sha256:raise ValueError('bad hash')
        with np.load(path,allow_pickle=False) as packet:return {k:packet[k] for k in packet.files}
    def restore(self,env,mj,packet,*,binding):
        self.restore_calls+=1;meta=json.loads(packet['metadata'].item())
        if meta['binding']!=binding:raise ValueError('bad binding')
        env.control,env.extra=packet['integration'].tolist()
        return json.loads(packet['history'].item()),packet['pending'].copy(),meta


def prepare(root,control=9,plan_start=7):
    native=FakeNative();codec=FakeCodec();env=NS(control=control,extra=1.25)
    source=root/'original-cut.npz';source.write_bytes(b'synthetic-source-cut-never-loaded')
    ci=dict(slot=dict(control=7,cut_id='test-cut',source_id='fte6101'),native_sha256=c.file_sha(source),rng_sha256='a'*64)
    rng=np.random.default_rng(1961)
    kwargs=dict(run_id='a2-test',binding='b'*64,cut_identity=ci,current=native.window([{'image':'previous'},{'image':'current'}],control),
        active_plan=Plan('active:7',plan_start,plan_start,tuple((.1+i*.01,0.) for i in range(6)),'fte6101'),
        policy_rng=rng,ambient_rng_getter=lambda:{'ambient':'exact-fake'},
        budget_counts=dict(controls=123,active_queries=11,restores=3,renders=125),committed_controls=control-7,
        schedule_digest='d'*64,env=env,mj=None,codec=codec,source_saved_cut=source,
        next_absolute_control=control,next_query_control=plan_start+6)
    receipt=c.make_checkpoint(root/'checkpoint',max_bytes=32768)(**kwargs)
    return kwargs,receipt,native,codec,env


def restore(kwargs,receipt,native,codec,env,budget=None,**updates):
    args=dict(spec=dict(run_id=kwargs['run_id'],binding=kwargs['binding']),expected_cut_identity=kwargs['cut_identity'],
              expected_schedule_digest=kwargs['schedule_digest'],source_saved_cut=kwargs['source_saved_cut'],
              budget=budget or Budget(kwargs['budget_counts']),env=env,mj=None,codec=codec,native=native)
    args.update(updates)
    return c.restore(receipt,**args)


class NativeCheckpointTests(unittest.TestCase):
    def test_capture_restore_all_fields_midblock_and_exhausted_queue(self):
        for control in [9,13]:
            with tempfile.TemporaryDirectory() as directory:
                root=Path(directory);kw,receipt,native,codec,env=prepare(root,control)
                before=copy.deepcopy(kw['policy_rng'].bit_generator.state)
                env.control=999;env.extra=2.5
                budget=Budget(kw['budget_counts']);budget.counts['restores']+=1;budget.counts['renders']+=1
                state=restore(kw,receipt,native,codec,env,budget)
                self.assertEqual(state.next_absolute_control,control)
                self.assertEqual(state.next_query_control,13)
                self.assertEqual(state.committed_controls,control-7)
                self.assertEqual(state.policy_rng.bit_generator.state,before)
                self.assertEqual(native.ambient,{'ambient':'exact-fake'})
                self.assertEqual((env.control,env.extra),(control,1.25))
                self.assertEqual(codec.last_pending.dtype,np.float32)
                self.assertEqual(codec.last_pending.shape,(13-control,2))
                self.assertEqual(state.active_plan.plan_id,'active:7')
                self.assertEqual(len(state.active_plan.actions),6)
                self.assertEqual(state.current.previous.model_observation(),{'image':'previous'})
                self.assertEqual(state.cumulative_counts['controls'],123)
                self.assertEqual(state.cumulative_counts['restores'],5)
                self.assertEqual(budget.completed_count,1)

    def test_source_checkpoint_and_receipt_hash_corruption_rejected(self):
        for target in ['source','checkpoint','receipt']:
            with tempfile.TemporaryDirectory() as directory:
                kw,receipt,native,codec,env=prepare(Path(directory))
                path=kw['source_saved_cut'] if target=='source' else Path(receipt['path']).parent/('NATIVE_STATE.npz' if target=='checkpoint' else 'COMPLETE.json')
                with path.open('ab') as stream:stream.write(b'changed')
                with self.assertRaises(ValueError):restore(kw,receipt,native,codec,env)
                self.assertEqual(codec.restore_calls,0)

    def test_wrong_run_binding_cut_schedule_or_counts_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            kw,receipt,native,codec,env=prepare(Path(directory))
            variants=[dict(spec=dict(run_id='wrong',binding=kw['binding'])),
                      dict(spec=dict(run_id=kw['run_id'],binding='x'*64)),
                      dict(expected_cut_identity=dict(kw['cut_identity'],rng_sha256='f'*64)),
                      dict(expected_schedule_digest='f'*64)]
            for counts in [dict(kw['budget_counts'],controls=122),dict(kw['budget_counts'],controls=124),dict(kw['budget_counts'],active_queries=10)]:
                variants.append(dict(budget=Budget(counts)))
            for variant in variants:
                with self.subTest(variant=variant),self.assertRaises(ValueError):restore(kw,receipt,native,codec,env,**variant)
            self.assertEqual(codec.restore_calls,0)

    def test_semantic_cursor_and_counter_tamper_refused_even_with_rehashed_receipt(self):
        for field,value in [('next_absolute_control',10),('next_query_control',15),('committed_controls',99),('plan_offset',5),
                            ('budget_counts',dict(controls=123,active_queries=12,restores=3,renders=125))]:
            with tempfile.TemporaryDirectory() as directory:
                kw,receipt,native,codec,env=prepare(Path(directory));path=Path(receipt['path'])
                proof=json.loads(path.read_bytes());proof[field]=value;path.write_text(json.dumps(proof))
                receipt.update(bytes=path.stat().st_size,sha256=c.file_sha(path))
                with self.subTest(field=field),self.assertRaises(ValueError):restore(kw,receipt,native,codec,env)

    def test_save_failure_never_publishes_complete_or_reuses_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);kw,_,_,codec,_=prepare(root)
            codec.fail_save=True;callback=c.make_checkpoint(root/'failed',max_bytes=32768)
            with self.assertRaises(RuntimeError):callback(**kw)
            self.assertFalse((root/'failed/COMPLETE.json').exists())
            with self.assertRaises(FileExistsError):callback(**kw)
            with self.assertRaises(FileExistsError):c.make_checkpoint(root/'checkpoint',max_bytes=32768)(**kw)

    def test_no_overwrite_atomic_json(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'COMPLETE.json';c.exclusive_json(path,{'valid':'first'})
            with self.assertRaises(FileExistsError):c.exclusive_json(path,{'valid':'second'})
            self.assertEqual(json.loads(path.read_bytes()),{'valid':'first'})

    def test_serving_and_observation_hash_namespaces_are_distinct_and_never_substituted(self):
        with tempfile.TemporaryDirectory() as directory:
            kw,receipt,native,codec,env=prepare(Path(directory));path=Path(receipt['path']);proof=json.loads(path.read_bytes())
            self.assertNotEqual(proof['input_sha256'],proof['observation_sha256'])
            self.assertEqual(proof['hash_namespaces'],c.HASH_NAMESPACES)
            self.assertEqual(restore(kw,receipt,native,codec,env).current.observation_sha256,proof['observation_sha256'])
            proof['observation_sha256']=proof['input_sha256'];path.write_text(json.dumps(proof))
            receipt.update(bytes=path.stat().st_size,sha256=c.file_sha(path))
            with self.assertRaises(ValueError):restore(kw,receipt,native,codec,env)


if __name__=='__main__':unittest.main()
