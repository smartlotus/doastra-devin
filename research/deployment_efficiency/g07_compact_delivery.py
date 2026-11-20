"""G07 compact delivery packager.

The integrated plan requires a delivery to be a *pack*, not a claim: a model card,
a manifest with hashes, the contracts the policy was trained and served under, the
measured size/latency/VRAM, condition-level success with intervals, the paired
teacher comparison, reproducible commands and an explicit simulation-only
statement - plus the naming discipline:

* every registered gate passed          -> ``DELIVERED_COMPACT_POLICY``
* only acceleration improved            -> ``DELIVERED_ACCELERATED_POLICY``
* the round did not pass quality        -> no delivery is written at all

It never invents numbers: everything comes from a report the evaluation round
already wrote (``g05-development-report-v1``, the schema the repaired evaluator
emits) plus the structure probe. A missing input is a refusal, not a blank field.

Deliberately a new module: the existing ``g07_delivery.py`` describes the G04 DDIM
round and must not be reused for this policy, per the plan.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

REPORT_SCHEMA = 'g05-development-report-v1'
COMPACT_NAME = 'DELIVERED_COMPACT_POLICY'
ACCELERATED_NAME = 'DELIVERED_ACCELERATED_POLICY'


def sha256_file(path):
    hasher = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def sha256_dir(path):
    """A directory digest: sorted relative names plus their hashes."""
    root = Path(path)
    entries = {}
    for item in sorted(root.rglob('*')):
        if item.is_file():
            entries[item.relative_to(root).as_posix()] = sha256_file(item)
    payload = json.dumps(entries, sort_keys=True, ensure_ascii=False,
                         separators=(',', ':'))
    return hashlib.sha256(payload.encode('utf-8')).hexdigest(), entries


def naming(report):
    """Apply the delivery naming discipline to a finished round."""
    gate = report.get('gate_result') or {}
    verdict = gate.get('verdict')
    candidates = gate.get('candidates') or {}
    passing = [name for name, state in candidates.items() if state.get('passed')]
    size_ok = all((state.get('checks') or {}).get('size', {}).get('passed', True) is not False
                  for state in candidates.values()) if candidates else False
    if verdict in ('G05_ADMISSION_PASS', 'G05_DEV_GATE_PASS', 'G06_CONFIRM_PASS') \
            and passing and size_ok:
        return COMPACT_NAME, passing, ('quality and size gates passed; the compact name is '
                                      'the only one that may be used')
    if not candidates:
        return None, [], 'the round carries no candidate result; nothing to deliver'
    if not passing:
        return None, [], ('no candidate passed the quality gates, so the round may not '
                          'produce a delivery; accelerate-only naming applies when the '
                          'round passed quality and only changed latency')
    return ACCELERATED_NAME, passing, ('candidates passed while the size gate did not, so '
                                       'this is an accelerated policy, never "compact"')


def model_card(protocol, report, probe, name, passing, *, checkpoint, checkpoint_digest):
    from research.deployment_efficiency import g05_protocol as protocol_mod
    teacher = report.get('teacher') or {}
    lines = [
        f'# MODEL CARD - {name}',
        '',
        f'- delivered: {time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}',
        f'- protocol: `{protocol["protocol_id"]}` ({protocol_mod.protocol_digest(protocol)[:12]})',
        f'- task: {protocol["task"]["name"]}; success = block within '
        f'{protocol["task"]["success_predicate"]["max_dxy_m"] * 1000:.0f} mm and yaw within '
        f'{protocol["task"]["success_predicate"]["max_yaw_error_deg"]:.0f} deg',
        f'- checkpoint: `{checkpoint}`',
        f'- checkpoint digest: `{checkpoint_digest}`',
        '',
        '## What is delivered',
        '',
        f'- candidate(s): {", ".join(passing)}',
        f'- teacher baseline on the same resets: {teacher.get("model_id")} '
        f'home {_rate(teacher.get("home_rate"))}, shifted macro '
        f'{_rate(teacher.get("shifted_macro_rate"))}',
        '',
        '## Contracts',
        '',
    ]
    info = protocol['information_contract']
    serving = protocol.get('serving_contract') or {}
    lines += [
        f'- observation: {info["n_obs_steps"]} frames of {info["n_cameras"]} cameras '
        f'({", ".join(info["camera_keys"])}), state width {info["state_dim"]}',
        f'- proprioception: {serving.get("proprioception", {}).get("state", "unknown")} '
        f'(the student does not see the teacher\'s proprioceptive history)',
        f'- chunk: horizon {info["horizon"]}, executed {info["executed_chunk_length"]} '
        f'per generation, action queue semantics',
        f'- time origin: student lane 0 is a[t]; teacher raw lane 0 is a[t-1] and the '
        f'served slice is {serving.get("action_execution", {}).get("teacher_served_slice", "?")}',
        f'- normalization: {protocol["normalization"]["source"]}, applied once',
        '',
        '## Measured size and latency',
        '',
    ]
    for model, entry in sorted((probe or {}).get('models', {}).items()):
        size = entry.get('size') or entry
        lines.append(f'- {model}: {size.get("parameter_count", "?")} parameters, '
                     f'{size.get("weights_bytes", "?")} bytes, p95 latency '
                     f'{size.get("latency_ms_p95", "?")} ms, peak VRAM '
                     f'{size.get("peak_vram_bytes", "?")} bytes')
    if not (probe or {}).get('models'):
        lines.append('- the structure probe is absent: no size or latency number is '
                     'delivered, because none was measured')
    lines += [
        '',
        '## Limits',
        '',
        '- simulation only: no robot hardware was used and none of this transfers '
        'without a new, separately authorized round',
        '- development evidence: this is not a confirmation round',
        '- the numbers above were measured on the resets named in the report; they say '
        'nothing about resets outside that window',
        '',
    ]
    return '\n'.join(lines)


def _rate(value):
    return 'n/a' if value is None else f'{value * 100:.1f}%'


def build(*, protocol_path, report_path, checkpoint, out_dir, probe_path=None):
    from research.deployment_efficiency import g05_protocol as protocol_mod
    protocol = protocol_mod.load_protocol(protocol_path)
    report = json.loads(Path(report_path).read_text(encoding='utf-8-sig'))
    if report.get('schema') != REPORT_SCHEMA:
        raise SystemExit(f'the delivery consumes a {REPORT_SCHEMA} report, got '
                         f"{report.get('schema')!r}")
    probe = json.loads(Path(probe_path).read_text(encoding='utf-8-sig')) \
        if probe_path and Path(probe_path).is_file() else None
    checkpoint = Path(checkpoint)
    if not checkpoint.exists():
        raise SystemExit(f'no checkpoint at {checkpoint}')
    name, passing, rationale = naming(report)
    if name is None:
        raise SystemExit(f'REFUSED: {rationale}')
    checkpoint_digest, checkpoint_files = sha256_dir(checkpoint)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'MODEL_CARD.md').write_text(
        model_card(protocol, report, probe, name, passing, checkpoint=str(checkpoint),
                   checkpoint_digest=checkpoint_digest), encoding='utf-8')
    (out / 'CONTRACTS.json').write_text(json.dumps({
        'schema': 'g07-contracts-v1',
        'protocol_id': protocol['protocol_id'],
        'information_contract': protocol['information_contract'],
        'serving_contract': protocol.get('serving_contract'),
        'normalization_modes': protocol['normalization']['modes'],
        'task': protocol['task'],
    }, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    (out / 'REPRO.md').write_text(
        '# Reproducing this delivery\n\n'
        f'- protocol: `{protocol_path}`\n'
        f'- evaluation report: `{report_path}`\n'
        f'- checkpoint: `{checkpoint}` (digest `{checkpoint_digest}`)\n'
        '- re-score: `python -B -m research.deployment_efficiency.g05_eval quality '
        '--include-students` with the protocol and results directory set by '
        '`G05_PROTOCOL_PATH` / `G05_RESULTS_DIR`\n'
        '- the run directory is digest-keyed, so a different protocol produces a '
        'different directory and never overwrites this evidence\n', encoding='utf-8')
    delivered = {item.name: sha256_file(item) for item in sorted(out.iterdir())
                 if item.is_file()}
    manifest = {
        'schema': 'g07-delivery-manifest-v1',
        'delivered_name': name,
        'naming_rationale': rationale,
        'passing_candidates': passing,
        'generated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'protocol_id': protocol['protocol_id'],
        'protocol_digest': protocol_mod.protocol_digest(protocol),
        'report': {'path': str(report_path), 'sha256': sha256_file(report_path)},
        'structure_probe': ({'path': str(probe_path), 'sha256': sha256_file(probe_path)}
                            if probe_path and Path(probe_path).is_file() else None),
        'checkpoint': {'path': str(checkpoint), 'digest': checkpoint_digest,
                       'files': len(checkpoint_files)},
        'artifacts': delivered,
        'simulation_only': True,
        'not_a_confirmation': True,
    }
    (out / 'MANIFEST.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False)
                                       + '\n', encoding='utf-8')
    return out, manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', required=True)
    parser.add_argument('--report', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--probe', default=None)
    parser.add_argument('--out', required=True)
    args = parser.parse_args(argv)
    out, manifest = build(protocol_path=args.protocol, report_path=args.report,
                          checkpoint=args.checkpoint, out_dir=args.out,
                          probe_path=args.probe)
    print(json.dumps({'out': str(out), 'name': manifest['delivered_name'],
                      'passing': manifest['passing_candidates'],
                      'rationale': manifest['naming_rationale']}, indent=2,
                     ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
