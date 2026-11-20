"""H6 evaluation on the frozen Linux World; no RealBackend or extra forward."""
import hashlib
import random
import time
import numpy as np
from .adapter import STATE_NAMES


def construct_world(bundle, binding, ledger):
    """Verify frozen Linux assets before construction; not an admission ticket."""
    import importlib.util
    import os
    import platform
    from pathlib import Path
    from research.pi0_min_train_20261021.core import sha
    if platform.system() != 'Linux' or os.environ.get('MUJOCO_GL') != 'osmesa':
        raise ValueError('Explicit Linux OSMesa process required')
    if np.__version__ != '2.2.6': raise ValueError('Pinned NumPy differs')
    root=Path(bundle).resolve()
    for asset in binding['assets']:
        path=(root/asset['path']).resolve();path.relative_to(root)
        if not path.is_file() or sha(path)!=asset['sha256'] or path.stat().st_size!=asset['bytes']:
            raise ValueError('Frozen Linux World or scene asset differs')
    source=root/'pusht_r2/world.py'
    if not any(a['path']=='pusht_r2/world.py' for a in binding['assets']):
        raise ValueError('World source absent from verified closure')
    spec=importlib.util.spec_from_file_location('pi0_frozen_linux_world',source)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.World({'scene':str(root/'scene/human_env.xml')},ledger)


class PartialEpisode(RuntimeError):
    def __init__(self, result, cause):
        super().__init__('UNKNOWN episode: '+type(cause).__name__)
        self.result = result


def fingerprint(world, images):
    h = hashlib.sha256()
    for value in (world.integration(world.live), world.model.body_pos, world.model.body_quat,
                  images['cam_top'], images['cam_side']):
        a = np.ascontiguousarray(value)
        h.update(str((a.shape, a.dtype.str)).encode()); h.update(a.tobytes())
    return h.hexdigest()


def contact(world):
    data, model = world.live, world.model
    return any({int(model.geom_bodyid[data.contact[i].geom1]),
                int(model.geom_bodyid[data.contact[i].geom2])} == {world.block, world.ee}
               for i in range(data.ncon))


def episode(world, server, *, root, delta, inference_seed, bounds, max_controls=1000,
            paired_initial=None, qualification=False, on_event=None):
    """Caller owns World ledger, durable reservations, checkpoint and persistence.

    bounds must be the separately accepted, source-bound action envelope.
    A finite illegal proposal is a failed policy episode before native writes.
    Any technical/nonfinite fault raises PartialEpisode with collected evidence.
    """
    import torch
    low, high = (np.asarray(v, np.float32) for v in bounds)
    if low.shape != (2,) or high.shape != (2,) or not np.isfinite([low,high]).all() or np.any(low >= high):
        raise ValueError('Explicit finite action envelope required')
    if max_controls != (6 if qualification else 1000):
        raise ValueError('Frozen scientific/qualification control cap differs')
    if list(delta) not in ([0.,0.],[.03,0.]):
        raise ValueError('Only frozen home and target_x_p030 conditions')
    condition='home' if list(delta)==[0.,0.] else 'target_x_p030'
    result = dict(root=root, condition=condition, delta=list(delta), qualification=qualification, status='RUNNING',
                  proposals=[], served=[], states=[], queries=0, contacts=[], camera_hashes=[],
                  inference_ms=[], physics_completed=0, controls_completed=0)
    baseline_physics = world.ledger.completed_physics.get('live', 0)
    emit = on_event or (lambda *_: None)

    def observe(state):
        images = world.images()
        for value in state.values():
            if not np.isfinite(value).all(): raise ValueError('Nonfinite native state')
        for camera in ('cam_top','cam_side'):
            a = np.asarray(images[camera])
            if a.shape != (224,224,3) or a.dtype != np.uint8 or float(a.std()) < 1:
                raise ValueError('Invalid native camera')
        result['states'].append(state)
        result['camera_hashes'].append({k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in images.items()})
        emit('observation', dict(state=state, cameras=result['camera_hashes'][-1]))
        frame = dict(images)
        frame.update(dict(zip(STATE_NAMES, state['joint_state'])))
        return images, frame

    try:
        server.reset()
        random.seed(inference_seed); np.random.seed(inference_seed); torch.manual_seed(inference_seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(inference_seed)
        state = world.reset(root, delta, kind='evaluation_resets')
        images, frame = observe(state)
        result['initial_fingerprint'] = fingerprint(world, images)
        if paired_initial is not None and paired_initial != result['initial_fingerprint']:
            raise ValueError('Paired initial integration/model/pixels differ')
        if state['dxy'] <= .015 and state['yaw_error_deg'] <= 5:
            result.update(status='INVALID', reason='INITIAL_SUCCESS', success=False)
        else:
            queue = []
            for step in range(max_controls):
                if not queue:
                    result['queries'] += 1
                    if result['queries'] > (max_controls+5)//6: raise ValueError('Query cap')
                    emit('query_entered',dict(step=step))
                    server.synchronize(); started=time.perf_counter()
                    chunk=np.asarray(server.chunk([frame]),np.float32)
                    server.synchronize(); result['inference_ms'].append((time.perf_counter()-started)*1000)
                    if chunk.shape != (16,2) or not np.isfinite(chunk).all():
                        raise ValueError('Nonfinite or invalid pi0 chunk')
                    emit('query_returned',dict(step=step,physical_chunk=chunk))
                    queue = [(step,j,a.copy()) for j,a in enumerate(chunk[:6])]
                query_step,lane,action = queue.pop(0)
                legal=bool(np.all(action>=low) and np.all(action<=high))
                result['proposals'].append(dict(step=step,query_step=query_step,lane=lane,action=action,legal=legal))
                emit('action_proposed',result['proposals'][-1])
                if not legal:
                    result.update(status='VALID_FAILURE',reason='ENVELOPE_REFUSAL',success=False)
                    break
                state=world.step(world.live,action,'live')
                world.ledger.commit()
                result['served'].append(action.copy()); result['controls_completed']+=1
                _,frame=observe(state); result['contacts'].append(contact(world))
                success=state['dxy']<=.015 and state['yaw_error_deg']<=5
                if success and not qualification:
                    result.update(status='VALID_SUCCESS',reason='FIRST_HIT',success=True)
                    break
            if result['status']=='RUNNING':
                result.update(status='QUALIFICATION_PREFIX_COMPLETE' if qualification else 'VALID_FAILURE',
                              reason='SIX_CONTROLS' if qualification else 'TIMEOUT',success=False)
        result['physics_completed']=world.ledger.completed_physics.get('live',0)-baseline_physics
        if result['physics_completed'] != 50*result['controls_completed']:
            raise ValueError('Completed physics/control mismatch')
        n=len(result['proposals'])
        result['envelope_compliance']=sum(x['legal'] for x in result['proposals'])/n if n else None
        return result
    except BaseException as error:
        result.update(status='UNKNOWN', error_type=type(error).__name__,
                      physics_completed=world.ledger.completed_physics.get('live',0)-baseline_physics)
        raise PartialEpisode(result,error) from error
