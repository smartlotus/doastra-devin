"""P2 evaluation implementation; freeze and qualify only AFTER training closes.

No model/environment is constructed by importing, testing pure contracts, or
reading training state. This file is outside the active training source seal.
"""
from pathlib import Path
from contextlib import contextmanager
import gc
import hashlib
import json
import os
import ctypes
import random
import time
import uuid

import numpy as np
import torch

from research import short01_act_model_20261017 as act
from research.skill_recovery import rollout
from research.state_robust_visual_control_20261018 import recovery_runtime as rt
from . import io



PROTOCOL=rt.PLAN/'EVALUATION_PROTOCOL.json'


def _host_awake(enable):
    """Keep this evaluation process awake on Windows; restore on exit."""
    if os.name != 'nt':
        return
    flags = 0x80000000
    if enable:
        flags |= 0x00000001 | 0x00000002
    ctypes.windll.kernel32.SetThreadExecutionState(flags)


class InitialSuccess(RuntimeError):
    pass


def conditions():
    return [dict(id='home',kind='home',delta=[0.,0.]),
            dict(id='target_x_m030',kind='target',delta=[-.03,0.]),
            dict(id='target_x_p030',kind='target',delta=[.03,0.]),
            dict(id='target_y_m030',kind='target',delta=[0.,-.03]),
            dict(id='target_y_p030',kind='target',delta=[0.,.03])]


def unit_key(source,arm,seed,root,cell):
    return f'{source}|{arm}|{seed}|{root}|{cell}'


def validate_action_receipts(row, arrays, chunks):
    n=row['steps'];actions=arrays['action_xy'];replans=arrays['replan_steps']
    if actions.shape!=(n,2) or not np.isfinite(actions).all():raise ValueError('Served action shape/value')
    if list(replans)!=list(range(0,n,6)) or len(chunks)!=len(replans):raise ValueError('H6 replan cadence changed')
    if n:
        expected=np.concatenate(chunks)[:n]
        if not np.array_equal(actions,expected):raise ValueError('Actual action is not own queued prediction lane')
    first=np.flatnonzero((arrays['dxy']<=.015)&(arrays['yaw_error_deg']<=5))
    if first.size and int(first[0])==0:raise ValueError('Initial success counted as a valid controlled trajectory')
    if row['success']!=bool(len(first)) or (len(first) and int(first[0])!=n):
        raise ValueError('First simultaneous success differs from saved result')


class NativeRecorder:
    """Count original calls, record native integration state, and reject bad resets before inference."""
    def __init__(self, backend, budget, paired_initials):
        self.backend=backend;self.b=budget;self.pairs=paired_initials;self.key=None
        self.unit_counts={};self.states=[];self.camera_receipts=[];self.first_obs=None;self.last_obs=None
        self.raw_step=backend.env.step;self.raw_render=backend.env.renderer.render;self.raw_mjstep=backend.mj.mj_step
        if int(.1/backend.env.model.opt.timestep)!=50:raise ValueError('Native substep count changed')
        def render(*args,**kwargs):
            self.count('renders');return self.raw_render(*args,**kwargs)
        def mjstep(model,data,*args,**kwargs):
            if model is not backend.env.model or data is not backend.env.data:raise ValueError('Unaccounted native simulator')
            self.count('physics');return self.raw_mjstep(model,data,*args,**kwargs)
        def step(action):
            self.count('controls')
            value=self.raw_step(action)
            self.last_obs=value[0]
            self.record_cameras(value[0])
            return value
        backend.env.renderer.render=render;backend.mj.mj_step=mjstep;backend.env.step=step
    def __getattr__(self,name):return getattr(self.backend,name)
    def count(self,field):
        if self.key is None:raise ValueError('Unassigned evaluation call')
        self.unit_counts[field]=self.unit_counts.get(field,0)+1
        self.b.s['actual'][field]=self.b.s['actual'].get(field,0)+1
        self.b.tick()
    def snapshot(self):
        mj=self.backend.mj;model=self.backend.env.model;data=self.backend.env.data
        spec=mj.mjtState.mjSTATE_INTEGRATION
        state=np.empty(mj.mj_stateSize(model,spec));mj.mj_getState(model,data,state,spec)
        if not np.isfinite(state).all():raise ValueError('Nonfinite native integration state')
        return state
    def record_cameras(self,obs):
        record={}
        for camera in ('cam_top','cam_side'):
            a=np.asarray(obs[camera])
            if a.shape!=(224,224,3) or a.dtype!=np.uint8 or float(a.std())<1:
                raise ValueError('Black/constant/invalid actual RGB camera')
            record[camera]=dict(sha256=rt.sha_array(a),std=float(a.std()))
        self.camera_receipts.append(record)
    def reset(self,condition,seed):
        obs=self.backend.reset(condition,seed)
        self.states=[];self.camera_receipts=[];self.first_obs=obs;self.last_obs=obs
        self.record_cameras(obs)
        initial=self.backend.truth(obs);self.initial=initial
        if not all(np.isfinite(v).all() for v in initial.values()):raise ValueError('Nonfinite initial task state')
        native=self.snapshot();self.initial_native=native
        # Task marker is a model field; it is NOT covered by mjSTATE_INTEGRATION.
        payload=np.concatenate([native,np.asarray(initial['target_xy']),
                                np.asarray([initial['target_yaw']]),np.asarray([self.backend.env.current_step])])
        fingerprint=rt.sha_array(payload);pair=f'{seed}|{condition["id"]}'
        if pair in self.pairs and self.pairs[pair]!=fingerprint:raise ValueError('Paired full initial state/goal differs')
        self.pairs[pair]=fingerprint;self.initial_fingerprint=fingerprint
        if initial['dxy']<=.015 and initial['yaw_error_deg']<=5:
            self.states=[native];raise InitialSuccess('Registered initially successful reset')
        return obs
    def truth(self,obs):
        value=self.backend.truth(obs)
        if not all(np.isfinite(v).all() for v in value.values()):raise ValueError('Nonfinite actual task state')
        self.states.append(self.snapshot());return value
    def close(self):
        self.backend.env.step=self.raw_step;self.backend.env.renderer.render=self.raw_render
        self.backend.mj.mj_step=self.raw_mjstep;self.backend.close()


class CountedServer:
    def __init__(self,server,native):self.server=server;self.native=native
    def chunk(self,window):
        self.native.count('queries');return self.server.chunk(window)
    def synchronize(self):self.server.synchronize()


class PredictionReceipt(torch.nn.Module):
    """Evaluation-only tap; the frozen shared serving/preprocessing stays intact."""
    def __init__(self,policy):
        super().__init__();self.policy=policy;self.predictions=[]
    def predict_action_chunk(self,batch):
        pred=self.policy.predict_action_chunk(batch)
        if tuple(pred.shape)!=(1,16,2) or not torch.isfinite(pred).all():
            raise ValueError('Invalid complete ACT prediction')
        self.predictions.append(pred[0].detach().cpu().numpy().copy())
        return pred


def validate_predictions(predictions,chunks,stats):
    if len(predictions)!=len(chunks):raise ValueError('Prediction receipt coverage differs')
    for prediction,chunk in zip(predictions,chunks):
        expected=rt.source_adapter.unnormalize(prediction[:6],stats['action']).astype(np.float32)
        if not np.array_equal(expected,chunk):raise ValueError('ACT16 to served6 transformation differs')


def episode(b,native,policy,stats,source,arm,seed,root,condition,max_controls=1000,engineering=False):
    key=unit_key(source,arm,seed,root,condition['id'])
    if engineering:key='qualification|'+key
    native.key=key;native.unit_counts={};b.storage(2*1024**2)
    if b.stopping():raise rt.Pause('STOP at complete evaluation-unit boundary')
    b.reserve(key,dict(attempts=1))
    probe=PredictionReceipt(policy)
    server=rt.Server(probe,stats,arm,guard=b.tick)
    try:
        row,arrays=rollout.trajectory(native,CountedServer(server,native),condition=condition,
            reset_seed=root,inference_seed=root+1000000+seed,mode='h6',horizon=6,
            executed_length=6,max_steps=max_controls,record_images=False)
        validate_action_receipts(row,arrays,server.chunks)
        validate_predictions(probe.predictions,server.chunks,stats)
    except InitialSuccess:
        row=dict(steps=0,success=False,initial_success=True,valid=False,timeout=False,
                 final_dxy=float(native.initial['dxy']),final_yaw_error_deg=float(native.initial['yaw_error_deg']))
        arrays=dict(dxy=np.asarray([native.initial['dxy']]),yaw_error_deg=np.asarray([native.initial['yaw_error_deg']]),
                    action_xy=np.zeros((0,2)),replan_steps=np.zeros(0,dtype=int))
    n=row['steps']
    expected=dict(controls=n,physics=50*n,renders=4+2*n,queries=(n+5)//6)
    if any(native.unit_counts.get(k,0)!=v for k,v in expected.items()):raise ValueError('Native/serving counters differ')
    if len(native.states)!=n+1:raise ValueError('Native state rows differ from controls')
    row.update(key=key,source_id=source,arm=arm,seed=seed,root=root,condition=condition['id'],
               initial_fingerprint=native.initial_fingerprint,contract_digest=b.c['digest'],
               actual_native_counts=native.unit_counts,engineering_only=engineering,
               served_predictions=6,native_ACT_predictions=16)
    arrays['native_state']=np.asarray(native.states)
    arrays['physical_chunks']=np.asarray(server.chunks,dtype=np.float32).reshape(-1,6,2)
    arrays['normalized_ACT16']=np.asarray(probe.predictions,dtype=np.float32).reshape(-1,16,2)
    arrays['cam_top_initial']=np.asarray(native.first_obs['cam_top'])
    arrays['cam_side_initial']=np.asarray(native.first_obs['cam_side'])
    arrays['cam_top_final']=np.asarray(native.last_obs['cam_top'])
    arrays['cam_side_final']=np.asarray(native.last_obs['cam_side'])
    folder=b.run/('evaluation_qualification' if engineering else 'evaluation_units')
    folder.mkdir(exist_ok=True,parents=True);name=hashlib.sha256(key.encode()).hexdigest();path=folder/(name+'.npz')
    if path.exists() or path.with_suffix('.json').exists():raise FileExistsError('Unresolved or already-committed unit; no replay')
    bound=sum(a.nbytes+8192 for a in arrays.values())+65536
    with io.STORE.atomic(path,bound) as f:np.savez_compressed(f,**arrays)
    io.write(path.with_suffix('.json'),dict(row=row,arrays_sha256=rt.sha(path),input_hashes=server.inputs,
                camera_hashes=native.camera_receipts,sparse_pixels_only=True,
                prediction_provenance=dict(normalized_ACT16_sha256=rt.sha_array(arrays['normalized_ACT16']),
                    physical_chunks_sha256=rt.sha_array(arrays['physical_chunks']),
                    lanes=list(range(6)),replan_steps=arrays['replan_steps'].tolist())))
    b.s['evaluation_completed'][key]=dict(receipt=str(path.with_suffix('.json')),sha256=rt.sha(path.with_suffix('.json')))
    b.commit();return row


def saved_row(record):
    if rt.sha(record['receipt'])!=record['sha256']:raise ValueError('Committed evaluation receipt changed')
    rec=rt.read(record['receipt']);arrays=Path(record['receipt']).with_suffix('.npz')
    if rt.sha(arrays)!=rec['arrays_sha256']:raise ValueError('Committed evaluation payload changed')
    return rec['row']


def restored_pairs(completed):
    pairs={}
    for item in completed.values():
        row=saved_row(item);key=f'{row["root"]}|{row["condition"]}'
        value=row['initial_fingerprint']
        if key in pairs and pairs[key]!=value:raise ValueError('Saved initial pairing already differs')
        pairs[key]=value
    return pairs


@contextmanager
def installed_hooks(replacements):
    installed=[]
    try:
        for target,name,value in replacements:
            original=getattr(target,name)
            setattr(target,name,value);installed.append((target,name,original))
        yield
    finally:
        failures=[]
        for target,name,original in reversed(installed):
            try:setattr(target,name,original)
            except BaseException as exc:failures.append(repr(exc))
        if failures:raise RuntimeError('Hook restoration failed: '+repr(failures))


def validate_qualification(row):
    if not row['valid']:raise RuntimeError('Fixed native qualification root invalid; no replacement')
    expected=dict(controls=6,physics=300,renders=16,queries=1)
    if row['steps']!=6 or any(row['actual_native_counts'].get(k,0)!=v for k,v in expected.items()):
        raise RuntimeError('Native qualification did not execute the fixed six-control prefix; no replacement')


def metered_constructor(name,factory,b):
    """Count calls during setup before per-episode recorder hooks exist."""
    import mujoco
    counters=dict(physics=0,renders=0,cnn_conv2d=0)
    original_step=mujoco.mj_step;original_render=mujoco.Renderer.render
    original_conv=torch.nn.Conv2d.forward;started=time.monotonic()
    def step(*args,**kw):
        counters['physics']+=1;b.s['actual']['physics']+=1;b.tick()
        return original_step(*args,**kw)
    def render(*args,**kw):
        counters['renders']+=1;b.s['actual']['renders']+=1;b.tick()
        return original_render(*args,**kw)
    def conv(*args,**kw):
        counters['cnn_conv2d']+=1;b.tick();return original_conv(*args,**kw)
    outcome='FAILED'
    try:
        with installed_hooks([(mujoco,'mj_step',step),(mujoco.Renderer,'render',render),
                              (torch.nn.Conv2d,'forward',conv)]):
            value=factory();outcome='RETURNED';return value
    finally:
        try:b.tick(True)
        finally:
            folder=b.run/'constructor_receipts';folder.mkdir(exist_ok=True)
            io.write(folder/(name+'_'+uuid.uuid4().hex+'.json'),dict(name=name,outcome=outcome,
                wall_s=time.monotonic()-started,actual_calls=counters,contract_digest=b.c['digest'],
                scope='mj_step,MuJoCo Renderer.render,torch Conv2d.forward during this constructor only; not every possible operator'))


