"""Fixed384 four-model native evaluator; no ACT-TIME interventions.

Adapted prospectively from act_time formal_evaluate SHA 6022f5001610ae7c0d6755f37c318c9b665d69d0b8bf5d8b5075e66b37ea266b; original source remains unchanged.
"""
import json
import os
from pathlib import Path
from research.pusht_formal_eval_20261024.ledger import digest, file_sha, read, Ledger, durable_new
from research.act_time_20261021.serving import Serving

JOINTS = ('Rotation', 'Pitch', 'Elbow', 'Wrist_Pitch', 'Wrist_Roll')


def event_writer(path, caps=None):
    counts = {}
    def event(kind, value):
        if caps is not None and kind in caps and counts.get(kind,0)>=caps[kind]:
            raise RuntimeError('Pre-call bound exhausted: '+kind)
        counts[kind] = counts.get(kind, 0) + 1
        # Per-substep counters are flushed with the control boundary. A crash
        # between boundaries stays UNKNOWN; never infer that all 50 returned.
        if kind in ('physics_reserved','physics_returned'):return
        with Path(path).open('a', encoding='utf8') as f:
            f.write(json.dumps(dict(kind=kind, value=value,counts=dict(counts)), allow_nan=False) + '\n')
            f.flush(); os.fsync(f.fileno())
    return event, counts


def success(state): return state['dxy'] <= .015 and state['yaw_error_deg'] <= 5


def evaluate(contract, folder, models, native_factory, publish_unit,
             publish_open, *, device='cuda', ensemble_class=None,before_unit=None,ledger_factory=Ledger):
    """Publisher must return a provider full-byte receipt before an episode commits."""
    import numpy as np
    import torch
    from research.pusht_act_pool_20261021.portable_unit.vendor_data import observation_numpy
    from research.pusht_act_pool_20261021.portable_unit.vendor_act import seed_all, tensor_digest
    ledger = ledger_factory(folder, contract)
    if set(models)!=set(contract["model_bindings"]): raise ValueError("Exact four validated models required")
    from research.pusht_act_pool_20261021.portable_unit.state import fingerprint as state_fingerprint
    from research.pusht_act_pool_20261021.portable_unit.manifest import digest as producer_digest
    for key,(model,stats,identity) in models.items():
        bound=contract['model_bindings'][key]
        if any(identity.get(k)!=bound[k] for k in ('model_id','dose','seed','step','checkpoint_sha256','normalization_sha256')):
            raise ValueError('Loaded model identity differs from frozen384 binding')
        if state_fingerprint(model.state_dict())!=bound['tensor_fingerprint']:
            raise ValueError('Loaded model tensor fingerprint differs')
        if producer_digest(stats)!=bound['normalization_sha256']:
            raise ValueError('Actual normalization statistics differ')
        if model.training or any(p.requires_grad for p in model.parameters()):raise ValueError('Frozen inference-only model required')
    weights={key:tensor_digest(value[0].state_dict()) for key,value in models.items()}
    pairs = {}; pixel_pairs = {}
    for unit in ledger.units:
        state = ledger.state(unit)
        if state in ('SUCCESS', 'FAILURE', 'INVALID_INITIAL'):
            row = read(ledger.directory(unit) / 'COMMIT.json')['row']
            pair = f"{row['root']}:{row['condition']}"
            if pair in pairs and pairs[pair] != row['initial_sha256']:
                raise ValueError('Saved paired initial states differ')
            pairs[pair] = row['initial_sha256']
            if pair in pixel_pairs and pixel_pairs[pair]!=row['initial_pixels_sha256']: raise ValueError("Saved paired pixels differ")
            pixel_pairs[pair]=row['initial_pixels_sha256']
    while (unit := ledger.next_unit()) is not None:
        if (Path(folder) / 'STOP').exists(): return ledger.summary()
        model,stats,identity=models[unit['model_id']];weight_sha=weights[unit['model_id']]
        if before_unit is not None:before_unit(unit)
        ledger.open(unit['id'])  # Must precede reset, model query or native construction.
        d = ledger.directory(unit['id'])
        open_receipt=publish_open(d/'OPEN.json',unit)
        if (open_receipt.get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK' or not open_receipt.get('file_id')
                or open_receipt.get('sha256')!=file_sha(d/'OPEN.json')
                or open_receipt.get('bytes')!=(d/'OPEN.json').stat().st_size):
            raise ValueError('Exact durable provider OPEN required before native work')
        durable_new(d/'OPEN_PROVIDER.json',open_receipt)
        caps=dict(control_entered=1000,physics_reserved=50000,
                  query_entered=167,
                  reset_entered=1,environment_construct_entered=1)
        event, counts = event_writer(d / 'EVENTS.jsonl',caps)
        native = serving = None
        try:
            native = native_factory(event)
            seed_all(unit['root'] + 1000000 + 7101)
            obs = native.reset(unit['root'], unit['condition']); initial = native.snapshot()
            fingerprint = digest(initial); pair = f"{unit['root']}:{unit['condition']}"
            if pair in pairs and pairs[pair] != fingerprint: raise ValueError('Paired native initial differs')
            pairs[pair] = fingerprint
            durable_new(d / 'INITIAL.json', initial)
            initial_pixels = {k: np.asarray(obs[k]).copy() for k in ('cam_top', 'cam_side')}
            with (d/'INITIAL_PIXELS.npz').open('xb') as f:
                np.savez_compressed(f,**initial_pixels);f.flush();os.fsync(f.fileno())
            import hashlib
            pixel_sha=hashlib.sha256(b''.join(initial_pixels[k].tobytes() for k in ('cam_top','cam_side'))).hexdigest()
            if pair in pixel_pairs and pixel_pairs[pair]!=pixel_sha: raise ValueError('Paired initial camera pixels differ')
            pixel_pairs[pair]=pixel_sha
            serving = Serving(model, 'ACT_H6', identity, stats['action'],
                              ensemble_class=ensemble_class,event_sink=event)
            serving.reset(unit['id'], contract['max_controls'])
            states = [initial]; actions = []; terminated = truncated = False
            if success(initial): outcome = 'INVALID_INITIAL'
            else:
                for _ in range(contract['max_controls']):
                    batch = observation_numpy({k: obs[k] for k in ('cam_top', 'cam_side')},
                                              np.asarray([obs[k] for k in JOINTS], np.float32), stats)
                    row = serving.step({k: torch.from_numpy(v[None]).to(device) for k, v in batch.items()})
                    executed=np.asarray(row['action_xy_m'],np.float32)
                    obs, _, terminated, truncated, _ = native.step(executed)
                    state = native.snapshot(); states.append(state); actions.append(executed.tolist())
                    event('post_action_state', state)
                    if bool(terminated) != success(state): raise ValueError('Native success predicate differs')
                    if truncated and len(actions)!=contract['max_controls']:
                        raise ValueError('Unexpected early native truncation')
                    if terminated or truncated: break
                outcome = 'SUCCESS' if terminated else 'FAILURE'
            n = len(actions)
            expected = dict(control_entered=n, control_returned=n, physics_reserved=50*n,
                            physics_returned=50*n, served_action=n,
                            query_returned=(n+5)//6)
            if any(counts.get(k, 0) != v for k, v in expected.items()):
                raise ValueError('Actual native/serving counters differ')
            if counts.get('query_entered', 0) != expected['query_returned']:
                raise ValueError('Unreturned inference query')
            if tensor_digest(model.state_dict()) != weight_sha: raise ValueError('Inference mutated model')
            durable_new(d / 'TRAJECTORY.json', dict(states=states, actions=actions,
                        trace=serving.trace, predictions=serving.predictions, counters=counts))
            with (d / 'PIXELS.npz').open('xb') as f:
                np.savez_compressed(f, **{'initial_'+k: v for k,v in initial_pixels.items()},
                                    **{'final_'+k: np.asarray(obs[k]) for k in initial_pixels})
                f.flush(); os.fsync(f.fileno())
            # Close native resources before declaring a completed scientific unit.
            serving.close();serving=None
            native.close();native=None
            result = dict(unit, outcome=outcome, steps=n, success=outcome=='SUCCESS', initial_sha256=fingerprint, initial_pixels_sha256=pixel_sha,
                          truncated=bool(truncated), identity=identity, counters=counts)
            durable_new(d / 'RESULT.json', result)
            receipt = publish_unit(d, unit)
            if receipt.get('tier') != 'PROVIDER_API_FULL_BYTE_SHA256_READBACK' or not receipt.get('file_id'):
                raise ValueError('Provider full-byte persistence not confirmed')
            durable_new(d / 'PROVIDER.json', receipt)
            ledger.commit(unit['id'], outcome, result,
                          ['OPEN_PROVIDER.json','INITIAL.json','INITIAL_PIXELS.npz', 'TRAJECTORY.json', 'EVENTS.jsonl', 'PIXELS.npz', 'RESULT.json', 'PROVIDER.json'])
        except BaseException as exc:
            # Published event bytes must remain immutable after an upload response loss.
            durable_new(d/'ERROR.json',dict(error_type=type(exc).__name__,native_counts=dict(counts)))
            raise
        finally:
            if serving is not None: serving.close()
            if native is not None: native.close()
    return ledger.summary()
