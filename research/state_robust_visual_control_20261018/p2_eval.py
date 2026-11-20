"""Source-aware FULL/MASK closed-loop evaluator for the P2 candidate."""
import hashlib
import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from research import short01_act_model_20261017 as model
from research.skill_recovery import rollout
from spatial.backend import RealBackend
from .p2_worker import ROOT, OUT, load_contract

RUN = ROOT / 'runs/state_robust_p2_20261018'
EXECUTION_CONTRACT = OUT / 'P2_CONTRACT_EXECUTION_20261018.json'


def conditions():
    return [
        {'id': 'home', 'kind': 'home', 'delta': [0.0, 0.0]},
        {'id': 'target_x_m030', 'kind': 'target', 'delta': [-0.03, 0.0]},
        {'id': 'target_x_p030', 'kind': 'target', 'delta': [0.03, 0.0]},
        {'id': 'target_y_m030', 'kind': 'target', 'delta': [0.0, -0.03]},
        {'id': 'target_y_p030', 'kind': 'target', 'delta': [0.0, 0.03]},
    ]


class SourceACTServer:
    def __init__(self, policy, stats, torch_module=torch):
        self.policy = policy
        self.stats = stats
        self.torch = torch_module

    def synchronize(self):
        if self.torch.cuda.is_available():
            self.torch.cuda.synchronize()

    def chunk(self, window):
        obs = window[-1]
        image_mean = np.asarray([.485, .456, .406], dtype=np.float32)[:, None, None]
        image_std = np.asarray([.229, .224, .225], dtype=np.float32)[:, None, None]
        values = {}
        for camera in ('cam_top', 'cam_side'):
            raw = np.asarray(obs[camera])
            if raw.shape != (224, 224, 3) or raw.dtype != np.uint8:
                raise ValueError('P2 RGB serving contract')
            values['observation.images.' + camera] = ((raw.astype(np.float32).transpose(2, 0, 1) / 255.0 -
                                                        image_mean) / image_std)
        joints = np.asarray([obs[k] for k in ('Rotation', 'Pitch', 'Elbow', 'Wrist_Pitch', 'Wrist_Roll')], dtype=np.float32)
        values['observation.state'] = (joints - np.asarray(self.stats['state']['mean'], dtype=np.float32)) / \
            np.asarray(self.stats['state']['std'], dtype=np.float32)
        batch = {key: self.torch.from_numpy(value[None]).cuda() for key, value in values.items()}
        self.policy.eval()
        with self.torch.inference_mode():
            predicted = self.policy.predict_action_chunk(batch)
        if predicted.shape != (1, 16, 2):
            raise ValueError('P2 ACT prediction shape')
        physical = predicted[0, :6].detach().cpu().numpy()
        physical = physical * np.asarray(self.stats['action']['std'], dtype=np.float32) + \
            np.asarray(self.stats['action']['mean'], dtype=np.float32)
        if not np.isfinite(physical).all() or np.abs(physical).max() > 1:
            raise ValueError('P2 absolute XY action contract')
        return physical.astype(np.float32)


def load_policy(checkpoint, seed):
    policy = model.make_model(seed)
    payload = torch.load(checkpoint, map_location='cuda', weights_only=False)
    policy.load_state_dict(payload['model'])
    policy.eval()
    return policy


def key(source_id, arm, seed, root_id, condition_id):
    return f'{source_id}|{arm}|{seed}|{root_id}|{condition_id}'


def _read_done(path):
    done = {}
    if path.exists():
        for line in path.read_text(encoding='utf8').splitlines():
            if line.strip():
                row = json.loads(line); done[row['key']] = row
    return done


def evaluate():
    contract = json.loads(EXECUTION_CONTRACT.read_text(encoding='utf8'))
    raw = json.dumps({k: v for k, v in contract.items() if k != 'contract_digest'},
                     ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()
    if hashlib.sha256(raw).hexdigest() != contract['contract_digest']:
        raise ValueError('P2 execution contract digest drift')
    if not contract['execution_enabled'] or not contract['launch_authorized']:
        raise RuntimeError('P2 execution is disabled until explicit contract enablement')
    rows_path = RUN / 'EVALUATION_ROWS.jsonl'; units = RUN / 'units'; units.mkdir(parents=True, exist_ok=True)
    done = _read_done(rows_path); started = time.monotonic(); conditions_by_id = {c['id']: c for c in conditions()}
    backend = RealBackend('cuda'); results=[]
    try:
        for source_id in contract['sources']:
            bundle = json.loads((ROOT / contract['source_bundles'][source_id]['path']).read_text(encoding='utf8'))
            for arm in ('FULL', 'MASK'):
                for seed in contract['seeds']:
                    checkpoint = RUN / source_id / arm / str(seed) / 'final.pt'
                    if not checkpoint.exists(): raise FileNotFoundError(checkpoint)
                    policy = load_policy(checkpoint, seed)
                    server = SourceACTServer(policy, bundle['stats'])
                    for root_id in contract['evaluation']['roots']:
                        for condition_id, condition in conditions_by_id.items():
                            k = key(source_id, arm, seed, root_id, condition_id)
                            if k in done:
                                results.append(done[k]); continue
                            if time.monotonic() - started > contract['budget']['stage_caps_seconds']['evaluation']:
                                raise RuntimeError('P2 evaluation activity cap')
                            obs = backend.reset(condition, int(root_id)); initial = backend.truth(obs)
                            initial_success = initial['dxy'] <= .015 and initial['yaw_error_deg'] <= 5
                            if initial_success:
                                row = dict(key=k, source_id=source_id, arm=arm, seed=seed, root=root_id,
                                           condition=condition_id, valid=False, initial_success=True,
                                           success=False, steps=0, queries=0, unit_status='INITIAL_SUCCESS_INVALID')
                                arrays = dict(dxy=np.asarray([initial['dxy']]), yaw_error_deg=np.asarray([initial['yaw_error_deg']]))
                            else:
                                obs2 = backend.reset(condition, int(root_id)); second = backend.truth(obs2)
                                if abs(second['dxy'] - initial['dxy']) > 1e-12 or abs(second['yaw_error_deg'] - initial['yaw_error_deg']) > 1e-9:
                                    raise ValueError('Initial reset identity drift')
                                row, arrays = rollout.trajectory(backend, server, condition=condition,
                                    reset_seed=int(root_id), inference_seed=int(root_id) + 1000000 + int(seed),
                                    mode='h6', horizon=16, executed_length=6, max_steps=1000, record_images=False)
                                row.update(key=k, source_id=source_id, arm=arm, seed=seed, root=root_id,
                                           condition=condition_id, initial_success=False, valid=True,
                                           queries=len(arrays['replan_steps']))
                            np.savez_compressed(units / (hashlib.sha256(k.encode()).hexdigest() + '.npz'), **arrays)
                            with rows_path.open('a', encoding='utf8') as f:
                                f.write(json.dumps(row, ensure_ascii=False) + '\n')
                            done[k] = row; results.append(row)
                    policy.cpu(); del policy
                    torch.cuda.empty_cache()
    finally:
        backend.close()
    summary = dict(status='COMPLETE_P2_EVALUATION', contract_digest=contract['contract_digest'],
                   registered=len(contract['sources']) * 2 * len(contract['seeds']) * len(contract['evaluation']['roots']) * len(contract['evaluation']['conditions']),
                   observed=len(done), rows_path=str(rows_path), activity_s=time.monotonic() - started,
                   no_endpoint_selection=True)
    (RUN / 'EVALUATION_RESULT.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf8')
    return summary


if __name__ == '__main__':
    print(json.dumps(evaluate(), ensure_ascii=False, indent=2))
