"""Offline, one-shot B1 receipt view. No provider calls or controller imports.

Acceptance totals reflect controller-committed receipt hashes, not fresh archive
verification or scientific success. All file observations may be stale; this
module never infers process liveness from a saved PID or HasExited field.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

UNKNOWN = 'UNKNOWN'
DEFAULT = Path(__file__).resolve().parents[2] / '.runtime/b1_remaining_kaggle_20261025/formal_batch001'
MODELS = [f'dose{dose}_seed{seed}' for seed in (886102, 886103) for dose in (30, 120)]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def snapshot(campaign):
    """Read existing small receipts only; UNKNOWN means absent/untrusted evidence."""
    root = Path(campaign).resolve()
    issues = []
    sources = {}

    def read(relative, required=False):
        path = root / relative
        sources.pop(str(relative), None)
        try:
            # Never follow receipt-supplied paths or symlinks outside this run.
            path.resolve().relative_to(root)
            raw = path.read_bytes()
            value = json.loads(raw.decode('utf-8-sig'))
            if not isinstance(value, dict):
                raise ValueError('expected JSON object')
            sources[str(relative)] = hashlib.sha256(raw).hexdigest()
            return value
        except FileNotFoundError:
            if required:
                issues.append(f'{relative}: UNKNOWN (missing)')
        except (OSError, ValueError, UnicodeError) as error:
            issues.append(f'{relative}: UNKNOWN ({type(error).__name__})')
        return {}

    controller = read('controller.json', required=True)
    commits = controller.get('committed_units')
    valid = (controller.get('schema') == 'b1.segment-controller.v1'
             and isinstance(commits, list))
    if not valid:
        issues.append('Accepted totals UNKNOWN: controller schema/committed_units unavailable')
        commits = []
    accepted = set()
    steps = {model: set() for model in MODELS}
    verified_updates = 0
    for commit in commits:
        try:
            index = commit['index']
            if type(index) is not int or not 0 <= index < 44 or index in accepted:
                raise ValueError('invalid or duplicate committed index')
            receipt_path = f'unit{index:03d}/export/B1_PREDECESSOR_ACCEPTANCE.json'
            receipt = read(receipt_path, required=True)
            model = MODELS[index // 11]
            step = (index % 11) * 1000
            unit_id = model + ('/initial0' if step == 0 else f'/step{step}')
            unit = receipt.get('unit', {})
            updates = 0 if step == 0 else 1000
            if (commit.get('unit_id') != unit_id or unit.get('id') != unit_id
                    or unit.get('model', {}).get('id') != model
                    or receipt.get('status') != 'KAGGLE_SEGMENT_FULL_STATE_ACCEPTED_NOT_CAMPAIGN_ADMISSION'
                    or receipt.get('provider_artifact_verified') is not True
                    or receipt.get('runtime_revision_sha256') != controller.get('runtime_revision_sha256')
                    or unit.get('optimizer_updates') != updates
                    or receipt.get('optimizer_updates') != updates
                    or receipt.get('cumulative_model_step') != step
                    or digest(receipt) != commit.get('receipt_sha256')
                    or (commit.get('receipt_file_sha256') is not None
                        and sources.get(receipt_path) != commit['receipt_file_sha256'])):
                raise ValueError('acceptance identity/hash/count mismatch')
            accepted.add(index)
            steps[model].add(step)
            verified_updates += updates
        except (AttributeError, KeyError, IndexError, TypeError, ValueError) as error:
            valid = False
            issues.append(f'Committed receipt UNKNOWN: {error}')

    units = []
    try:
        directories = sorted(p for p in root.glob('unit[0-9][0-9][0-9]') if p.is_dir())
    except OSError as error:
        directories = []
        issues.append(f'Unit enumeration UNKNOWN ({type(error).__name__})')
    for directory in directories:
        prefix = directory.name
        index = int(prefix[4:])
        progress = read(f'{prefix}/PROGRESS.json')
        submission = read(f'{prefix}/lifecycle/SUBMISSION.json')
        observation = read(f'{prefix}/BATCH_OBSERVATION.json')
        terminal = read(f'{prefix}/BATCH_TERMINAL_0.json')
        error = read(f'{prefix}/UNIT_ERROR.json')
        manual = read(f'{prefix}/MANUAL_CANCEL_REQUIRED.json')
        provider_status, observed = UNKNOWN, UNKNOWN
        if submission and observation.get('submission') == submission:
            provider_status = observation.get('status', UNKNOWN)
            observed = observation.get('observed_utc', UNKNOWN)
        elif observation:
            issues.append(f'{prefix}: provider observation identity UNKNOWN')
        terminal_status = terminal.get('status', {})
        if isinstance(terminal_status, dict):
            terminal_status = terminal_status.get('status', UNKNOWN)
        metadata = terminal.get('after', {}).get('metadata', {}) if isinstance(terminal.get('after', {}), dict) else {}
        if not isinstance(metadata, dict):
            metadata = {}
        terminal_matches = bool(submission) and all(
            metadata.get(k) == submission.get(v)
            for k, v in [('id', 'kernel_id'), ('ref', 'ref'), ('currentVersionNumber', 'version')])
        ref = submission.get('ref', '')
        url = 'https://www.kaggle.com/code/' + ref if isinstance(ref, str) and re.fullmatch(r'[\w-]+/[\w-]+', ref) else UNKNOWN
        if not submission and isinstance(manual.get('url'), str):
            url = manual['url']  # Intended target only; IDs may never have been returned.
        units.append(dict(unit=prefix, accepted=index in accepted,
                          stage=progress.get('stage', UNKNOWN),
                          progress_observed_utc=progress.get('updated_utc', UNKNOWN),
                          provider_status=provider_status, provider_observed_utc=observed,
                          terminal_status=terminal_status if terminal_matches else UNKNOWN,
                          terminal_observed_utc=terminal.get('observed_utc', UNKNOWN) if terminal_matches else UNKNOWN,
                          submission=submission or UNKNOWN, manual_url=url,
                          # Old errors remain visible but are not current blockers once committed.
                          error=error.get('error_type', UNKNOWN),
                          error_is_historical=index in accepted,
                          manual_cancel_required=bool(manual) and index not in accepted))
    blockers = []
    capacity = read('LOCAL_CAPACITY.json')
    if (capacity.get('index') == controller.get('next_index')
            and capacity.get('next_unit_admissible') is False):
        blockers.append('Local capacity wait; no successor submitted: '
                        + str(capacity.get('shortfall_bytes', UNKNOWN)) + ' bytes short')
    if controller.get('stop_requested') or (root / 'STOP').exists():
        blockers.append('STOP requested; successor admission is blocked')
    for unit in units:
        if not unit['accepted'] and unit['error'] != UNKNOWN:
            blockers.append(f"{unit['unit']}: {unit['error']}; consult original error/closeout receipts")
        if unit['manual_cancel_required']:
            blockers.append(f"{unit['unit']}: retained manual-cancel alert; release is not confirmed here")
    # Re-read the controller, but never retry or write. Concurrent advancement is explicit.
    initial_hash = sources.get('controller.json')
    read('controller.json', required=True)
    if sources.get('controller.json') != initial_hash:
        valid = False
        issues.append('Controller changed during read; totals UNKNOWN, rerun this one-shot view')
    completed = sum(values == set(range(0, 10001, 1000)) for values in steps.values())
    return dict(observed_utc=datetime.now(timezone.utc).isoformat(), campaign=str(root),
                controller_status=controller.get('status', UNKNOWN),
                accepted_optimizer_updates=verified_updates if valid else UNKNOWN,
                verified_updates_lower_bound=verified_updates, optimizer_update_target=40000,
                completed_models=completed if valid else UNKNOWN, model_target=4,
                process_liveness=UNKNOWN, process_identity=UNKNOWN,
                process_note='No live OS identity probe performed; saved PID/HasExited is not liveness evidence.',
                acceptance_note='Committed acceptance receipts only; no fresh archive audit or scientific-success claim.',
                provider_note='Last locally recorded provider status, not a live network query.',
                units=units, local_capacity=capacity or UNKNOWN, blockers=blockers, issues=issues)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, default=DEFAULT)
    parser.add_argument('--json', action='store_true', help='Print structured evidence view')
    args = parser.parse_args(argv)
    result = snapshot(args.campaign)
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(f"Observed: {result['observed_utc']} | {result['campaign']}")
        print(f"Accepted optimizer updates: {result['accepted_optimizer_updates']}/40000 | Completed models: {result['completed_models']}/4")
        print(f"Controller: {result['controller_status']} | Process liveness/identity: UNKNOWN")
        for unit in result['units']:
            print(f"{unit['unit']}: accepted={unit['accepted']} | provider={unit['provider_status']} observed={unit['provider_observed_utc']} | terminal={unit['terminal_status']} | stage={unit['stage']}")
            print(f"  Exact manual URL: {unit['manual_url']}")
        for item in result['blockers'] + result['issues']:
            print('  ' + item)
        print(result['provider_note'])
        print(result['acceptance_note'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
