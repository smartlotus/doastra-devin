"""The same actual H6 loop for bounded source prefixes and complete development episodes."""
from copy import deepcopy
import numpy as np
from research.skill_recovery import common
from research.control_induced_transfer import native_entry
from research.privileged_native_cut import native
from research.teacher_state_effect.branch import integration
from research.p1_closeout.runtime import progress
from research.perception_lifecycle.probe import camera_stats
from . import data,models

def finish(c,ledger,case):
    chunks,a=data.joined(ledger.run,case['key'],c);last=chunks[-1]
    row=dict(contract_digest=c['digest'],case_key=case['key'],phase=case['phase'],root_seed=case['root_seed'],reset_seed=case['root_seed'],
        endpoint_sha256=case['endpoint_sha256'],controls=len(a['action_xy']),start_step=case['start_step'],
        last_step=last['last_step'],success=last['success'],source_seed=case.get('source_seed'),
        initial_state_sha256=case['initial_state_sha256'],model=case.get('model'),valid=True)
    data.validate_rollout(c,case,row,a);common.episode_unit(ledger.run,'rollouts',case['key'],row=row,arrays=a)
    return row,a

def run(c,ledger,case,initial,backend,get_student,*,fresh=False,restore_callback=None):
    if restore_callback is not None:
        ledger.state['active_rollout']=case['key'];ledger.save()
    if restore_callback is None:restore_callback=native_entry.restore
    done=common.episode_unit(ledger.run,'rollouts',case['key'])
    if done:data.validate_rollout(c,case,*done);return done
    pointer=data.index(ledger.run,case['key'])
    if pointer:
        row,a=common.episode_unit(ledger.run,'roll_chunks',pointer['last_key'])
        if row['success'] or row['last_step']>=case['limit']:return finish(c,ledger,case)
        packet=data.end_packet(a,ledger.run,c)
    else:packet=initial
    ledger.boundary()
    if fresh and pointer is None:
        history=deepcopy(packet['window'])
        if (not np.array_equal(integration(backend),packet['integration'])
            or not np.array_equal(backend.env.model.body_pos,packet['body_pos'])
            or not np.array_equal(backend.env.model.body_quat,packet['body_quat'])
            or backend.env.np_random.bit_generator.state!=packet['rng']):raise ValueError('fresh source reset packet differs')
    else:
        ledger.reserve(native_restores=1,rendered_pairs=1)
        history=restore_callback(backend,packet,lambda:None)
    world=native.World(backend)
    if world.substeps!=50:raise ValueError('actual substeps changed')
    if native.reached(world.truth()):
        if not pointer:raise ValueError('source/evaluation entry already successful')
    else:
        while backend.env.current_step<case['limit']:
            ledger.boundary();step=int(backend.env.current_step)
            if case['phase']=='source' and step==72:
                old=common.episode_unit(ledger.run,'cuts',case['key'])
                packet=native_entry.capture(backend,history,pending_actions=[])
                if old is None:common.episode_unit(ledger.run,'cuts',case['key'],
                    row=dict(contract_digest=c['digest'],source_seed=case['source_seed'],root_seed=case['root_seed'],cut_step=72),arrays=native_entry.arrays(packet))
                elif not np.array_equal(old[1]['integration'],packet['integration']):raise ValueError('source72entry identity changed')
            for frame in history:
                if not all(camera_stats(frame[v],c['camera_health'])['healthy'] for v in ('cam_top','cam_side')):
                    raise ValueError('actual policy camera unhealthy')
            query_key=case['key']+'|q|'+str(step)
            proposal=models.prediction(c,ledger,backend,history,query_key,case['endpoint_sha256'],get_student)
            take=min(6,case['limit']-step);block_key=case['key']+'|chunk|'+str(step)
            ledger.begin_live(block_key,step,take,'roll_chunks')
            states=[world.truth()];integrations=[integration(backend)];actions=[];success=False
            for action in proposal[:take]:
                obs,_,terminated,truncated,_=backend.env.step(action);state=world.truth();success=native.reached(state)
                if bool(terminated)!=success or (truncated and not success and backend.env.current_step!=1000):raise ValueError('original task predicate/horizon changed')
                if not np.array_equal(state['mocap_xy'].astype(np.float32),action):raise ValueError('student target was changed/clipped')
                states.append(state);integrations.append(integration(backend));actions.append(action.copy())
                history=[history[-1],deepcopy(obs)]
                if success or truncated:break
            previous=pointer['last_key'] if pointer else None
            data.chunk(ledger.run,c,dict(case,backend=backend),previous,step,states,integrations,actions,history,query_key,success)
            ledger.finish_live();pointer=data.index(ledger.run,case['key'])
            progress(ledger.run,case['phase'],case_key=case['key'],episode_step=int(backend.env.current_step))
            if success:break
    return finish(c,ledger,case)
