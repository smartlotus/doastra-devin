"""Small deterministic counterexamples for the new block handback path."""
import ast
from collections import deque
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np


def array_sha(array):
    return sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


class HandbackTests(unittest.TestCase):
    def setup_trial(self):
        code=ast.parse(Path(__file__).with_name('worker.py').read_bytes())
        functions=[node for node in code.body if isinstance(node,ast.FunctionDef) and node.name in ('require','trial')]
        env=SimpleNamespace(current_step=988,data=SimpleNamespace(mocap_pos=np.zeros((1,3))),mocap_id=0)
        reference=SimpleNamespace(endpoint=None)
        actions=[];histories=[];comparisons=[]
        def step(action):
            env.current_step+=1;env.data.mocap_pos[0,:2]=action
            actions.append((env.current_step,action.copy(),reference.endpoint))
            return {'step':env.current_step},0.,False,env.current_step==1000,{'dxy':.04,'dyaw':8.}
        env.step=step
        ledger=SimpleNamespace(reserve=lambda *_a,**_k:None,finish=lambda:None,guard=lambda:None)
        original=np.tile(np.array([.15,.1],np.float32),(6,1))
        sibling=np.tile(np.array([.2,.1],np.float32),(6,1))
        case=dict(id='fixture',cut_control=988,failing_endpoint=1,sibling_endpoint=3,
                  snapshot_binding={'source':'fixture'},queries=[dict(block_sha256=array_sha(original)),dict(block_sha256=array_sha(sibling))])
        def restore(*_a,**kwargs):
            self.assertEqual(kwargs['binding'],case['snapshot_binding'])
            env.current_step=988
            return [{'step':987},{'step':988}],np.empty((0,2),np.float32),dict(step=988,input_sha256='h')
        def load_head(_reference,index,*_a):
            reference.endpoint=index
        def query(_reference,history,*_a):
            histories.append([frame['step'] for frame in history])
            return original.copy() if reference.endpoint==1 else sibling.copy()
        def prepare(previous,current,*,previous_step,current_step):
            self.assertEqual(previous['step'],previous_step)
            self.assertEqual(current['step'],current_step)
            return [previous,current],str(current_step)
        def compare(expected,actual,_stream):
            self.assertEqual(expected,actual);comparisons.append(actual['step'])
        def commit(path,row):
            path.write_text(json.dumps(row),encoding='utf-8')
        scope={'np':np,'json':json,'deque':deque,'array_sha':array_sha,'restore':restore,'load_head':load_head,
               'query':query,'prepare_history':prepare,'integration':lambda env,_mj:np.array([env.current_step]),
               'compare':compare,'commit':commit}
        exec(compile(ast.Module(body=functions,type_ignores=[]),'handback-function','exec'),scope)
        states={}
        for s in range(989,1001):
            states[s]=dict(kind='control',step=s,action=original[0].tolist(),observation_sha256=str(s),
                           integration_sha256=array_sha(np.array([s])),success=False,truncated=s==1000,
                           dxy_m=.04,yaw_deg=8.)
        queries={s:dict(raw=original.tolist(),raw_sha256=array_sha(original),served_sha256=array_sha(original)) for s in (988,994)}
        args=[{'action_bounds_m':[[0.,0.],[1.,1.]]},case,None,{},states,queries,reference,None,None,None,ledger,env,None,None]
        return scope,args,actions,histories,comparisons,original,sibling

    def test_original_suffix_keeps_exact_archive_and_absolute_horizon(self):
        scope,args,actions,histories,comparisons,original,_=self.setup_trial()
        with TemporaryDirectory() as path:
            args[2]='ORIGINAL'
            result=scope['trial'](*args,Path(path))
        self.assertEqual(result['status'],'TIMEOUT')
        self.assertEqual(result['controls'],12)
        self.assertEqual(result['absolute_terminal_control'],1000)
        self.assertEqual(comparisons,list(range(989,1001)))
        self.assertEqual(histories,[[987,988],[993,994]])
        self.assertTrue(all(np.array_equal(row[1],original[0]) for row in actions))

    def test_sibling_exactly_six_actions_then_original_uses_actual_history(self):
        scope,args,actions,histories,comparisons,original,sibling=self.setup_trial()
        with TemporaryDirectory() as path:
            args[2]='SIBLING_BLOCK'
            result=scope['trial'](*args,Path(path))
        self.assertEqual(result['controls'],12)
        self.assertEqual(histories,[[987,988],[987,988],[993,994]])
        self.assertTrue(all(np.array_equal(row[1],sibling[0]) for row in actions[:6]))
        self.assertTrue(all(np.array_equal(row[1],original[0]) for row in actions[6:]))
        self.assertEqual(comparisons,[])
        self.assertTrue(all(row[2]==1 for row in actions))

    def test_wrong_original_cut_query_stops_before_any_action(self):
        scope,args,actions,*_=self.setup_trial()
        args[1]['queries'][0]['block_sha256']='0'*64
        with TemporaryDirectory() as path,self.assertRaises(ValueError):
            args[2]='SIBLING_BLOCK'
            scope['trial'](*args,Path(path))
        self.assertEqual(actions,[])


if __name__=='__main__':
    unittest.main()
