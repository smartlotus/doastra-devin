"""Run the frozen paired 36 episodes; model and provider bindings are mandatory."""
import json
import os
from pathlib import Path
from .formal_contract import digest, file_sha, read, validate, validate_model_manifest
from .formal_ledger import Ledger, durable_new
from .serving import Serving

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


def evaluate(contract, folder, model, stats, identity, native_factory, publish_unit,
             publish_open, *, device='cuda', ensemble_class=None,before_unit=None):
    """Publisher must return a provider full-byte receipt before an episode commits."""
    import numpy as np
    import torch
    from research.pusht_act_pool_20261021.portable_unit.vendor_data import observation_numpy
    from research.pusht_act_pool_20261021.portable_unit.vendor_act import seed_all, tensor_digest
    ledger = Ledger(folder, contract); weight_sha = tensor_digest(model.state_dict())
    pairs = {}
    for unit in ledger.units:
        state = ledger.state(unit)
        if state in ('SUCCESS', 'FAILURE', 'INVALID_INITIAL'):
            row = read(ledger.directory(unit) / 'COMMIT.json')['row']
            pair = f"{row['root']}:{row['condition']}"
            if pair in pairs and pairs[pair] != row['initial_sha256']:
                raise ValueError('Saved paired initial states differ')
            pairs[pair] = row['initial_sha256']
    while (unit := ledger.next_unit()) is not None:
        if (Path(folder) / 'STOP').exists(): return ledger.summary()
        if before_unit is not None:before_unit(unit)
        ledger.open(unit['id'])  # Must precede reset, model query or native construction.
        d = ledger.directory(unit['id'])
        publish_open(d/'OPEN.json',unit)  # Durable remote OPEN before native work.
        caps=dict(control_entered=1000,physics_reserved=50000,
                  query_entered=167 if unit['arm']=='ACT_H6' else 1000,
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
            serving = Serving(model, unit['arm'], identity, stats['action'],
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
                            query_returned=(n+5)//6 if unit['arm']=='ACT_H6' else n)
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
            result = dict(unit, steps=n, success=outcome=='SUCCESS', initial_sha256=fingerprint,
                          truncated=bool(truncated), identity=identity, counters=counts)
            durable_new(d / 'RESULT.json', result)
            receipt = publish_unit(d, unit)
            if receipt.get('tier') != 'PROVIDER_API_FULL_BYTE_SHA256_READBACK' or not receipt.get('file_id'):
                raise ValueError('Provider full-byte persistence not confirmed')
            durable_new(d / 'PROVIDER.json', receipt)
            ledger.commit(unit['id'], outcome, result,
                          ['INITIAL.json','INITIAL_PIXELS.npz', 'TRAJECTORY.json', 'EVENTS.jsonl', 'PIXELS.npz', 'RESULT.json', 'PROVIDER.json'])
        except BaseException as exc:
            event('unit_exception',dict(error_type=type(exc).__name__,native_counts=dict(counts)))
            raise
        finally:
            if serving is not None: serving.close()
            if native is not None: native.close()
    return ledger.summary()


def preflight(contract_path, root):
    contract = read(contract_path); validate(contract, root)
    manifest = read(Path(root) / contract['bindings']['model_manifest']['path'])
    validate_model_manifest(manifest, contract, root)
    return contract
