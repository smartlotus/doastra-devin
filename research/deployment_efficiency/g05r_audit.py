"""G05R teacher-target time-alignment audit (P1 of the serving-repair plan).

The G05 DISTILLED arm trained a 16-lane student against a 16-lane teacher target
compared lane for lane. That is wrong: LeRobot's teacher emits
``a[t-1 .. t+14]`` while the expert/student lanes are ``a[t .. t+15]``, so the old
pairing supervised one student output with two different times. This module
measures the defect instead of asserting it.

For a fixed, deterministic 256-window sample of the frozen train split it reports,
lane by lane:

* ``expert_current6``  - the expert lanes ``a[t .. t+5]`` (what the student is asked for)
* ``teacher_old6``     - the cached raw lanes ``0:6`` (the pre-repair KD target)
* ``teacher_aligned6`` - the cached raw lanes ``1:7`` (LeRobot's served slice)
* ``teacher_served6``  - the real teacher's served output, only with ``--with-served``
  and a GPU; otherwise recorded as ``NOT_MEASURED`` rather than assumed

The sanity condition the plan registers is ``teacher_aligned6 ~= teacher_served6``.
That needs the GPU path; the offline half is complete without it and is what tells
us whether the old target was systematically the wrong timestep.

Everything here reads the historical cache read-only and never rewrites it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

AUDIT_VERSION = 1
DEFAULT_WINDOWS = 256
DEFAULT_CACHE = ROOT / 'runs/g05_teacher_cache_da970844c304'
RESULTS_DIR = ROOT / 'reports/deployment_direction_20261004'
DEFAULT_PROTOCOL = RESULTS_DIR / 'G05R_PROTOCOL.json'
RUNS_BUNDLE = ROOT / 'runs/g05_data_bundle/bundle.json'


def sha256_file(path):
    hasher = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_historical_cache(cache_root):
    """Read a pre-repair cache read-only, verifying it against its own receipt.

    ``g05_teacher_cache.read_cache`` deliberately refuses this cache under the
    repair protocol (the sampling contract changed), so the audit loads it by
    explicit path and re-verifies the receipt hash itself. It is never used to
    train anything under the repaired identity.
    """
    import numpy as np
    root = Path(cache_root)
    receipt = json.loads((root / 'RECEIPT.json').read_text(encoding='utf-8-sig'))
    manifest = json.loads((root / 'MANIFEST.json').read_text(encoding='utf-8-sig'))
    targets_path = root / 'TARGETS.npy'
    if receipt.get('complete') is not True:
        raise SystemExit(f'{root}: the historical cache is not marked complete')
    actual = sha256_file(targets_path)
    if receipt.get('targets_sha256') and actual != receipt['targets_sha256']:
        raise SystemExit(f'{root}: TARGETS.npy hash {actual} does not match the receipt; '
                         'refusing to audit drifted material')
    targets = np.load(targets_path, mmap_mode='r')
    return {'root': str(root), 'receipt': receipt, 'manifest': manifest,
            'targets': targets, 'receipt_sha256': sha256_file(root / 'RECEIPT.json'),
            'targets_sha256': actual, 'label': 'PRE_REPAIR_CACHE'}


def select_windows(manifest, count, seed_text):
    """Deterministic window sample drawn from the cache's own window list.

    Drawing from the cache list (rather than re-planning) guarantees every audit
    window has a cached teacher target and that only train-split material enters.
    """
    import numpy as np
    windows = list(manifest['window_ids'])
    if count >= len(windows):
        return sorted(windows)
    seed = int.from_bytes(hashlib.sha256(seed_text.encode('utf-8')).digest()[:8], 'little')
    rng = np.random.default_rng(seed)
    picked = rng.choice(len(windows), size=int(count), replace=False)
    return sorted(windows[int(index)] for index in picked)


def _lane_metrics(candidate, reference):
    """MAE/RMSE plus motion-direction agreement between two ``(n, T, 2)`` blocks."""
    import numpy as np
    diff = np.asarray(candidate, dtype=np.float64) - np.asarray(reference, dtype=np.float64)
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    metrics = {'mae_m': mae, 'rmse_m': rmse}
    if candidate.shape[1] >= 2:
        step_candidate = np.diff(np.asarray(candidate, dtype=np.float64), axis=1)
        step_reference = np.diff(np.asarray(reference, dtype=np.float64), axis=1)
        dot = np.sum(step_candidate * step_reference, axis=-1)
        norm = (np.linalg.norm(step_candidate, axis=-1)
                * np.linalg.norm(step_reference, axis=-1))
        cosine = np.where(norm > 0, dot / np.where(norm > 0, norm, 1.0), np.nan)
        metrics['direction_cosine'] = float(np.nanmean(cosine)) if np.any(
            ~np.isnan(cosine)) else None
        if step_reference.shape[-1] == 2:
            agree = (np.sign(step_candidate[..., 0]) == np.sign(step_reference[..., 0])) & \
                    (np.sign(step_candidate[..., 1]) == np.sign(step_reference[..., 1]))
            metrics['direction_sign_agreement'] = float(np.mean(agree))
    return metrics


def _per_lane(old6, aligned6, expert6):
    import numpy as np
    rows = []
    for lane in range(old6.shape[1]):
        rows.append({
            'lane': lane,
            'old_vs_expert': _lane_metrics(old6[:, lane:lane + 1], expert6[:, lane:lane + 1]),
            'aligned_vs_expert': _lane_metrics(aligned6[:, lane:lane + 1],
                                               expert6[:, lane:lane + 1]),
            'old_vs_aligned': _lane_metrics(old6[:, lane:lane + 1], aligned6[:, lane:lane + 1]),
        })
    return rows


def audit(protocol, cache, bundle, dataset, window_ids, *, with_served=None,
          cache_loader=None):
    """Measure the old/aligned/served targets against the expert lanes."""
    import numpy as np
    from research.deployment_efficiency import g05_protocol as protocol_mod

    windows = {window['window_id']: window for window in cache['manifest']['windows']}
    targets = cache['targets']
    index = {wid: position for position, wid in enumerate(cache['manifest']['window_ids'])}
    start, end = protocol_mod.serving_slice_teacher(protocol)
    executed = end - start

    expert_blocks, old_blocks, aligned_blocks, cells, anchors, used = [], [], [], [], [], []
    for window_id in window_ids:
        window = windows.get(window_id)
        if window is None:
            raise SystemExit(f'window {window_id} is not in the audited cache')
        material = dataset.window_arrays(window['episode_id'], int(window['anchor']))
        expert = np.asarray(material['expert_actions'], dtype=np.float32)
        if expert.shape[0] < executed:
            continue
        full = np.asarray(targets[index[window_id]], dtype=np.float32)
        if full.shape != (int(protocol['information_contract']['horizon']), 2):
            raise SystemExit(f'window {window_id}: cached teacher chunk has shape '
                             f'{full.shape}, expected the registered raw horizon')
        expert_blocks.append(expert[:executed])
        old_blocks.append(full[:executed])
        aligned_blocks.append(full[start:end])
        cells.append(material['cell'])
        anchors.append(int(window['anchor']))
        used.append(window_id)

    if not expert_blocks:
        raise SystemExit('no auditable window carried enough expert lanes')
    expert6 = np.stack(expert_blocks)
    old6 = np.stack(old_blocks)
    aligned6 = np.stack(aligned_blocks)

    report = {
        'schema': 'g05r-target-alignment-audit-v1',
        'audit_version': AUDIT_VERSION,
        'tool': {'path': 'research/deployment_efficiency/g05r_audit.py',
                 'sha256': sha256_file(Path(__file__).resolve()),
                 'note': 'the audit is deliberately outside the protocol source closure; '
                         'it is analysis, so it pins itself instead of gating runs'},
        'protocol_id': protocol['protocol_id'],
        'protocol_digest': protocol_mod.protocol_digest(protocol),
        'generated_utc': None,
        'serving_slices': {'teacher_served': [int(start), int(end)],
                           'student_served': list(protocol_mod.serving_slice_student(protocol)),
                           'executed_chunk_length': int(executed)},
        'source_cache': {'root': cache['root'], 'label': cache['label'],
                         'receipt_sha256': cache['receipt_sha256'],
                         'targets_sha256': cache['targets_sha256'],
                         'targets_shape': list(targets.shape)},
        'windows': {'requested': len(window_ids), 'audited': int(expert6.shape[0]),
                    'train_split_only': True,
                    'anchors_min': int(min(anchors)), 'anchors_max': int(max(anchors))},
        'overall': {
            'old_vs_expert': _lane_metrics(old6, expert6),
            'aligned_vs_expert': _lane_metrics(aligned6, expert6),
            'old_vs_aligned': _lane_metrics(old6, aligned6),
        },
        'per_lane': _per_lane(old6, aligned6, expert6),
        'per_cell': {},
        'served_check': {'status': 'NOT_MEASURED',
                         'reason': 'the served teacher output needs the GPU path '
                                   '(--with-served); this run did not take it',
                         'registered_tolerance': ((protocol.get('serving_contract') or {})
                                                  .get('served_equivalence') or {}).get(
                                                     'tolerance'),
                         'on_mismatch': ((protocol.get('serving_contract') or {})
                                         .get('served_equivalence') or {}).get(
                                            'on_mismatch')},
    }
    for cell in sorted(set(cells)):
        mask = np.asarray([value == cell for value in cells])
        report['per_cell'][cell] = {
            'windows': int(mask.sum()),
            'old_vs_expert': _lane_metrics(old6[mask], expert6[mask]),
            'aligned_vs_expert': _lane_metrics(aligned6[mask], expert6[mask]),
        }

    overall = report['overall']
    old_mae = overall['old_vs_expert']['mae_m']
    aligned_mae = overall['aligned_vs_expert']['mae_m']
    report['verdict'] = {
        'aligned_closer_than_old': bool(aligned_mae < old_mae),
        'old_minus_aligned_mae_m': float(old_mae - aligned_mae),
        'interpretation': ('the pre-repair KD target carried the teacher action for the '
                           'previous timestep at every lane; the measured gap is the '
                           'supervision error the DISTILLED arm trained under'
                           if aligned_mae < old_mae else
                           'the two candidate targets are not separated on this sample; '
                           'do not claim a temporal defect from this audit alone'),
    }
    if with_served is not None:
        report['served_check'] = with_served(used, old6, aligned6, expert6)
    return report


def _served_probe(protocol, cache, _window_ids, bundle, dataset, device='cuda',
                  limit=32):
    """Run the real teacher's served path over the audited windows (needs a GPU).

    Returns the sanity verdict the plan registers: the aligned slice of the raw
    sample must reproduce the served output under the same fixed RNG. This is the
    step that turns ``teacher_aligned6 = teacher_served6`` from an assumption
    into a measurement.
    """
    def probe(used_ids, old6, aligned6, expert6):
        import numpy as np
        from research.deployment_efficiency import g05_teacher_cache as cache_mod
        from research.deployment_efficiency.g05_teacher_cache import _observation
        server = cache_mod.TeacherChunkServer(protocol)
        server.load()
        try:
            windows = {window['window_id']: window for window in cache['manifest']['windows']}
            picked = list(used_ids)[:limit]
            served = []
            for window_id in picked:
                window = windows[window_id]
                material = dataset.window_arrays(window['episode_id'], int(window['anchor']))
                # The build-time seed comes from the cache manifest, not from
                # window_seed(protocol, ...): the seed formula embeds protocol_id,
                # so re-deriving it under the repair identity would sample with a
                # different RNG than the cache was built with (the 2026-10-05
                # seed-bug finding: a cross-identity comparison stamped a ~22 mm
                # divergence onto a contract that is about slicing, not sampling).
                if 'seed' not in window:
                    raise SystemExit(f'window {window_id}: the cache manifest does not '
                                     'record the build-time seed; equivalence cannot '
                                     'be measured fail-closed')
                served.append(np.asarray(
                    server.chunk(_observation(material), int(window['seed'])),
                    dtype=np.float32))
            served6 = np.stack([chunk[slice_teacher(protocol)] for chunk in served])
            aligned = aligned6[:served6.shape[0]]
            registered = ((protocol.get('serving_contract') or {})
                          .get('served_equivalence') or {})
            max_diff = float(np.max(np.abs(aligned - served6)))
            allowed = float(registered.get('max_abs_diff_m', 0.0))
            return {'status': 'MEASURED', 'windows': int(served6.shape[0]),
                    'device': device,
                    'rng': 'the build-time per-window seed recorded in the cache '
                           'manifest',
                    'seed_source': 'manifest_recorded_build_seed',
                    'tolerance': registered.get('tolerance'), 'max_abs_diff_m': max_diff,
                    'registered_max_abs_diff_m': allowed,
                    'verdict': 'PASS' if max_diff <= allowed else 'FAIL',
                    'on_mismatch': registered.get('on_mismatch'),
                    'aligned_vs_served': _lane_metrics(aligned, served6)}
        finally:
            server.close()
    return probe


def slice_teacher(protocol):
    from research.deployment_efficiency import g05_protocol as protocol_mod
    start, end = protocol_mod.serving_slice_teacher(protocol)
    return slice(start, end)


def build_dataset(protocol, bundle_path):
    from research.deployment_efficiency import g05_data
    from research.deployment_efficiency.g05_contract import NormalizationContract
    bundle = json.loads(Path(bundle_path).read_text(encoding='utf-8-sig'))
    dataset = g05_data.WindowDataset(bundle, NormalizationContract.from_protocol(protocol),
                                     bundle['train_ids'])
    return bundle, dataset


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', default=str(DEFAULT_PROTOCOL))
    parser.add_argument('--cache', default=str(DEFAULT_CACHE))
    parser.add_argument('--bundle', default=str(RUNS_BUNDLE))
    parser.add_argument('--windows', type=int, default=DEFAULT_WINDOWS)
    parser.add_argument('--out', default=str(RESULTS_DIR / 'G05R_TARGET_ALIGNMENT_AUDIT.json'))
    parser.add_argument('--with-served', action='store_true',
                        help='also run the real teacher served path (needs a GPU)')
    args = parser.parse_args(argv)

    from research.deployment_efficiency import g05_protocol as protocol_mod
    protocol = protocol_mod.load_protocol(args.protocol)
    cache = load_historical_cache(args.cache)
    _bundle, dataset = build_dataset(protocol, args.bundle)
    window_ids = select_windows(cache['manifest'], args.windows,
                                f"{protocol['protocol_id']}|alignment-audit-v{AUDIT_VERSION}")
    probe = _served_probe(protocol, cache, window_ids, _bundle, dataset) \
        if args.with_served else None
    report = audit(protocol, cache, _bundle, dataset, window_ids, with_served=probe)
    import time
    report['generated_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({'out': str(out), 'windows': report['windows'],
                      'overall': report['overall'], 'verdict': report['verdict']},
                     indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
