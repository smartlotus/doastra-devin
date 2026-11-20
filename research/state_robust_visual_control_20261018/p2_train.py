"""Source-aware ACT training for the frozen two-source P2 contract."""
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import torch

from research import short01_act_model_20261017 as model
from .p2_worker import ROOT, OUT, load_contract, verify_source_bundles
from .source_dataset import SourceDataset

RUN = ROOT / 'runs/state_robust_p2_20261018_v2'
EXECUTION_CONTRACT = OUT / 'P2_CONTRACT_EXECUTION_20261018.json'
UPDATES = 5000
CHECKPOINT_STEPS = (0, 1000, 2000, 3000, 4000, 5000)


def digest(value):
    h = hashlib.sha256()
    if isinstance(value, dict):
        for key in sorted(value):
            h.update(str(key).encode()); h.update(digest(value[key]).encode())
    elif isinstance(value, torch.Tensor):
        h.update(str(value.dtype).encode()); h.update(value.detach().cpu().contiguous().numpy().tobytes())
    elif isinstance(value, (list, tuple)):
        for item in value: h.update(digest(item).encode())
    else: h.update(repr(value).encode())
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')
    os.replace(tmp, path)


def contract_and_bundles():
    contract = json.loads(EXECUTION_CONTRACT.read_text(encoding='utf8'))
    raw = json.dumps({k: v for k, v in contract.items() if k != 'contract_digest'},
                     ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()
    if hashlib.sha256(raw).hexdigest() != contract['contract_digest']:
        raise ValueError('P2 execution contract digest drift')
    if not contract['execution_enabled'] or not contract['launch_authorized']:
        raise RuntimeError('P2 execution is disabled until explicit contract enablement')
    bundles = {}
    for source_id, item in contract['source_bundles'].items():
        path = ROOT / item['path']
        bundles[source_id] = json.loads(path.read_text(encoding='utf8'))
    return contract, bundles


def storage_check(contract):
    usage = shutil.disk_usage(ROOT)
    used = sum(p.stat().st_size for p in RUN.rglob('*') if p.is_file()) if RUN.exists() else 0
    cap = contract['budget']['persistent_output_cap_bytes']
    floor = contract['budget']['free_floor_bytes']
    temp = contract['budget']['temporary_checkpoint_reservation_bytes']
    if used + temp > cap or usage.free < floor + temp:
        raise RuntimeError('P2 storage admission failed during training')
    return dict(used_bytes=used, free_bytes=usage.free, cap_bytes=cap,
                floor_bytes=floor, temporary_bytes=temp)


def checkpoint(folder, step, policy, optimizer, scheduler, sampler, seed, source_id, arm, contract_digest):
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / ('final.pt' if step == UPDATES else f'recovery_{step:05d}.pt')
    if target.exists():
        return dict(path=str(target), sha256=hashlib.sha256(target.read_bytes()).hexdigest(), step=step)
    payload = dict(step=step, seed=seed, source_id=source_id, arm=arm,
                   contract_digest=contract_digest, model=policy.state_dict(),
                   optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                   sampler=sampler.state(), rng=model.rng_state())
    tmp = target.with_suffix('.pt.tmp')
    with tmp.open('xb') as f:
        torch.save(payload, f); f.flush(); os.fsync(f.fileno())
    check = torch.load(tmp, map_location='cpu', weights_only=False)
    if digest(payload) != digest(check):
        raise ValueError('Checkpoint readback identity mismatch')
    os.replace(tmp, target)
    receipt = dict(path=str(target), step=step, seed=seed, source_id=source_id, arm=arm,
                   sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                   state_identity=digest(payload), contract_digest=contract_digest,
                   bytes=target.stat().st_size)
    atomic_json(target.with_suffix('.json'), receipt)
    # Keep the final endpoint plus only the latest two recovery generations;
    # the contract's 13 GiB cap is a real storage gate for all eight models.
    if step != UPDATES:
        recoveries = sorted(folder.glob('recovery_*.pt'))
        for old in recoveries[:-2]:
            old_receipt = old.with_suffix('.json')
            old.unlink()
            if old_receipt.exists():
                old_receipt.unlink()
    return receipt


def train_one(contract, bundle, source_id, arm, seed, activity):
    folder = RUN / source_id / arm / str(seed)
    result_path = folder / 'RESULT.json'
    if result_path.exists():
        return json.loads(result_path.read_text(encoding='utf8'))
    storage_check(contract)
    started = time.monotonic()
    torch.set_num_threads(2)
    policy = model.make_model(seed)
    initial = model.tensor_digest(policy.state_dict())
    peer = RUN / source_id / ('MASK' if arm == 'FULL' else 'FULL') / str(seed) / 'INITIALIZATION.json'
    if peer.exists():
        peer_data = json.loads(peer.read_text(encoding='utf8'))
        if peer_data['initial_model_sha256'] != initial:
            raise ValueError('FULL/MASK step-zero initialization mismatch')
    atomic_json(folder / 'INITIALIZATION.json', dict(source_id=source_id, arm=arm, seed=seed,
                                                     initial_model_sha256=initial,
                                                     contract_digest=contract['contract_digest']))
    optimizer, scheduler = model.optimizer_and_scheduler(policy, updates=UPDATES)
    dataset = SourceDataset(bundle, 'train', arm)
    sampler = model.Sampler([int(row['steps']) for row in dataset.rows], seed + (0 if arm == 'FULL' else 1000000))
    validations = {}
    checkpoint(folder, 0, policy, optimizer, scheduler, sampler, seed, source_id, arm, contract['contract_digest'])
    for step in range(1, UPDATES + 1):
        if (ROOT / 'STOP').exists() or (RUN / 'STOP').exists():
            checkpoint(folder, step - 1, policy, optimizer, scheduler, sampler, seed, source_id, arm, contract['contract_digest'])
            raise RuntimeError('P2 STOP at update boundary')
        metrics = model.update(policy, optimizer, scheduler, dataset, sampler, guard=lambda: None)
        if step in CHECKPOINT_STEPS[1:]:
            validations[str(step)] = model.validation(policy, SourceDataset(bundle, 'validation', arm))
            checkpoint(folder, step, policy, optimizer, scheduler, sampler, seed, source_id, arm, contract['contract_digest'])
        if time.monotonic() - started + activity['seconds'] > contract['budget']['stage_caps_seconds']['training']:
            raise RuntimeError('P2 training activity cap')
        if step % 100 == 0:
            atomic_json(folder / 'PROGRESS.json', dict(step=step, source_id=source_id, arm=arm,
                                                       seed=seed, loss=metrics['stochastic_cvae_loss']))
    final = checkpoint(folder, UPDATES, policy, optimizer, scheduler, sampler, seed, source_id, arm, contract['contract_digest'])
    result = dict(status='COMPLETE_P2_TRAINING_ENDPOINT', source_id=source_id, arm=arm, seed=seed,
                  step=UPDATES, initial_model_sha256=initial, final_checkpoint=final,
                  validation_steps=validations, total_parameters=sum(p.numel() for p in policy.parameters()),
                  elapsed_s=time.monotonic()-started, no_endpoint_selection=True)
    atomic_json(result_path, result)
    policy.cpu(); del policy, optimizer, scheduler; torch.cuda.empty_cache()
    return result


def run_training():
    contract, bundles = contract_and_bundles()
    RUN.mkdir(parents=True, exist_ok=True)
    activity = {'seconds': 0.0}
    results=[]
    from spatial.runtime import ProjectLock, require_idle
    with ProjectLock(RUN):
        require_idle('cuda', 0)
        for source_id in contract['sources']:
            for seed in contract['seeds']:
                for arm in ('FULL','MASK'):
                    result = train_one(contract, bundles[source_id], source_id, arm, seed, activity)
                    activity['seconds'] += result.get('elapsed_s', 0.0)
                    results.append(result)
    atomic_json(RUN/'TRAINING_RESULT.json', dict(status='COMPLETE_P2_TRAINING', contract_digest=contract['contract_digest'], results=results, activity_s=activity['seconds']))
    return results


if __name__ == '__main__':
    run_training()
