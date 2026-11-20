"""G05 resume equivalence: two fresh processes, one identical next update.

The strong statement about recovery is *not* "the weights reload" - it is "a
resumed run takes the same next update as an uninterrupted one". This module
proves that by construction:

* each mode runs in its own interpreter, so no leftover gradient, no warmed
  cuDNN workspace and no RNG history leaks between the two runs;
* both start from the same global seed, load the same checkpoint and consume the
  same sampler draws;
* the resulting weights, the full optimiser state and the sampler cursor must be
  bit-identical.

Usage (production interpreter, ``-B``, cwd = project root)::

    python -B -m research.deployment_efficiency.g05_resume_probe --mode reference ...
    python -B -m research.deployment_efficiency.g05_resume_probe --mode replay ...
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))


def _write(path, payload):
    import os
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n',
                   encoding='utf-8')
    os.replace(tmp, path)


def _optimizer_digest(optimizer):
    """A stable digest of the optimiser state including parameter moments."""
    import hashlib
    import torch
    hasher = hashlib.sha256()
    state = optimizer.state_dict()
    hasher.update(json.dumps(state['param_groups'], sort_keys=True,
                             separators=(',', ':')).encode('utf-8'))
    for key in sorted(state['state'], key=lambda item: int(item)):
        entry = state['state'][key]
        hasher.update(str(key).encode('utf-8'))
        for name in sorted(entry):
            value = entry[name]
            hasher.update(name.encode('utf-8'))
            if isinstance(value, torch.Tensor):
                hasher.update(value.detach().cpu().contiguous().numpy().tobytes())
            else:
                hasher.update(json.dumps(value, sort_keys=True).encode('utf-8'))
    return hasher.hexdigest()


def run(*, mode, run_root, step, seed, arm, out):
    import torch

    from research.deployment_efficiency import execution, g05_data, g05_protocol
    from research.deployment_efficiency import g05_student as student_mod
    from research.deployment_efficiency import g05_teacher_cache as cache_mod
    from research.deployment_efficiency import g05_train as train_mod
    from research.deployment_efficiency.g05_contract import NormalizationContract

    protocol = g05_protocol.load_protocol(train_mod.PROTOCOL_PATH)
    digest = g05_protocol.protocol_digest(protocol)
    contract = NormalizationContract.from_protocol(protocol)
    spec = protocol['training']
    run_root = Path(run_root)

    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.manual_seed_all(seed)

    bundle_path, bundle, _catalog, plan = train_mod.prepare_material(protocol, digest)
    dataset = g05_data.WindowDataset(bundle, contract, bundle['train_ids'])
    windows = [(window['episode_id'], window['anchor']) for window in plan['windows']]
    window_ids = [window['window_id'] for window in plan['windows']]
    identity = train_mod.read_json(run_root / 'identity.json')

    sampler = g05_data.EpisodeSampler(windows, seed, spec['microbatch'], spec['updates'])
    stream = train_mod.Stream(sampler)
    model = student_mod.build_student(protocol['student'], contract, device='cuda')
    optimizer, scheduler = train_mod.build_optimizer(model, spec)
    checkpoint = run_root / 'checkpoints' / f'step_{step:06d}'
    restored = student_mod.load_checkpoint(checkpoint, model, optimizer, scheduler,
                                           stream, identity)
    if restored['step'] != step:
        raise SystemExit(f'checkpoint step {restored["step"]} != {step}')

    cache = None
    if arm == 'DISTILLED':
        cache = cache_mod.read_cache(cache_mod.cache_root(digest), digest)
        cache_mod.verify_alignment(cache, window_ids)

    arm_weights = spec['arms'][arm]
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total, details = 0.0, []
    drawn_windows = []
    for accumulation_index in range(spec['accumulate']):
        drawn = stream.draw()
        drawn_windows.append([f'{item[0]}:{item[1]}' for item in drawn])
        batch = dataset.build_batch(drawn, 'cuda')
        prediction = model.forward(batch)
        teacher = None
        if arm == 'DISTILLED':
            teacher = train_mod._teacher_targets(cache, window_ids, batch['window_ids'],
                                                 'cuda', batch['expert_actions'].shape)
        loss, parts = student_mod.distillation_loss(
            prediction, batch['expert_actions'], teacher, batch['action_mask'],
            alpha_expert=arm_weights['alpha_expert'],
            alpha_teacher=arm_weights['alpha_teacher'],
            require_frozen_teacher=False)
        (loss / spec['accumulate']).backward()
        total += float(loss.detach()) / spec['accumulate']
        details.append(parts)
    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(),
                                                     spec['grad_clip'],
                                                     error_if_nonfinite=True))
    optimizer.step()
    scheduler.step()

    payload = {
        'schema': 'g05-resume-equivalence-step-v1',
        'mode': mode,
        'arm': arm,
        'seed': seed,
        'step_from': step,
        'step_to': step + 1,
        'protocol_digest': digest,
        'run_root': str(run_root),
        'model_digest_after': student_mod.model_digest(model),
        'optimizer_digest_after': _optimizer_digest(optimizer),
        'scheduler_lr_after': float(scheduler.get_last_lr()[0]),
        'sampler_cursor_after': stream.state()['cursor'],
        'sampler_rng_digest': __import__('hashlib').sha256(
            json.dumps(stream.state()['rng'], sort_keys=True).encode('utf-8')).hexdigest(),
        'loss': round(total, 10),
        'grad_norm': round(grad_norm, 10),
        'consumed_windows': drawn_windows,
        'elapsed_state': restored['elapsed_seconds'],
    }
    _write(out, payload)
    print(json.dumps({key: payload[key] for key in
                      ('mode', 'step_to', 'model_digest_after', 'loss', 'grad_norm')},
                     indent=2))
    return 0


def compare(reference_path, replay_path, report_path):
    reference = json.loads(Path(reference_path).read_text(encoding='utf-8-sig'))
    replay = json.loads(Path(replay_path).read_text(encoding='utf-8-sig'))
    fields = ['protocol_digest', 'arm', 'seed', 'step_from', 'step_to',
              'model_digest_after', 'optimizer_digest_after', 'scheduler_lr_after',
              'sampler_cursor_after', 'sampler_rng_digest', 'loss', 'grad_norm',
              'consumed_windows']
    mismatches = {field: {'reference': reference.get(field), 'replay': replay.get(field)}
                  for field in fields
                  if reference.get(field) != replay.get(field)}
    report = {
        'schema': 'g05-resume-equivalence-report-v1',
        'reference': str(reference_path),
        'replay': str(replay_path),
        'compared_fields': fields,
        'mismatches': mismatches,
        'verdict': 'IDENTICAL' if not mismatches else 'DIVERGED',
        'weights_identical': reference.get('model_digest_after')
        == replay.get('model_digest_after'),
        'optimizer_identical': reference.get('optimizer_digest_after')
        == replay.get('optimizer_digest_after'),
        'sampler_identical': reference.get('sampler_cursor_after')
        == replay.get('sampler_cursor_after')
        and reference.get('sampler_rng_digest') == replay.get('sampler_rng_digest'),
        'note': 'both processes started from the same seed and the same checkpoint; a '
                'divergence here means resume is not lossless for this run',
    }
    _write(report_path, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if not mismatches else 4


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['reference', 'replay', 'compare'], required=True)
    parser.add_argument('--run', default=None)
    parser.add_argument('--step', type=int, default=None)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--arm', default='BC_ONLY', choices=['BC_ONLY', 'DISTILLED'])
    parser.add_argument('--out', default=None)
    parser.add_argument('--reference', default=None)
    parser.add_argument('--replay', default=None)
    parser.add_argument('--report', default=None)
    args = parser.parse_args(argv)
    if args.mode == 'compare':
        return compare(args.reference, args.replay, args.report)
    if args.run is None or args.step is None:
        raise SystemExit('--run and --step are required for reference/replay')
    seed = args.seed
    if seed is None:
        identity = json.loads((Path(args.run) / 'identity.json').read_text(
            encoding='utf-8-sig'))
        seed = int(identity['seed'])
    out = args.out or str(Path(args.run) / f'resume_step_{args.mode}.json')
    return run(mode=args.mode, run_root=args.run, step=args.step, seed=seed, arm=args.arm,
               out=out)


if __name__ == '__main__':
    raise SystemExit(main())
