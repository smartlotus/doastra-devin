#!/usr/bin/env python3
"""Fail-closed document validator. It does not authorize or launch any experiment.

Structural validation requires jsonschema. Launch mode adds documentary checks
and rehashes only explicit small qualification receipts, not large model inputs.
A successful check still requires the existing project runtime's real admission.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def structural_errors(data: dict[str, Any]) -> list[str]:
    try:
        import jsonschema
    except ImportError:
        return ['DEPENDENCY_MISSING: jsonschema; no structural validation claimed']
    schema = json.loads((PACKAGE_ROOT / 'contracts/CONTRACT_SCHEMA.json').read_text())
    validator = jsonschema.Draft202012Validator(schema)
    return [f'{"/".join(str(x) for x in err.absolute_path)}: {err.message}'
            for err in sorted(validator.iter_errors(data), key=lambda e: str(list(e.absolute_path)))]


def _utc(value: str | None) -> datetime:
    if not value:
        raise ValueError('missing UTC timestamp')
    result = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if result.tzinfo is None:
        raise ValueError('timezone missing')
    return result.astimezone(timezone.utc)


def _receipt(root: Path, relative: str | None, expected: str | None, label: str) -> list[str]:
    if not relative or not expected:
        return [f'{label}: unbound path/hash']
    rel = Path(relative)
    if rel.is_absolute() or '..' in rel.parts:
        return [f'{label}: path must be project relative without traversal']
    if any(p.lower().startswith('.env') or p.lower() in {'credentials','secrets','.ssh','.git'} for p in rel.parts):
        return [f'{label}: sensitive path denied']
    p = (root / rel).resolve()
    if not p.is_relative_to(root) or p.suffix.lower() not in {'.json','.md','.txt'}:
        return [f'{label}: unsafe receipt path']
    try:
        if p.stat().st_size > 2 * 1024 ** 2:
            return [f'{label}: receipt exceeds bounded read size']
        with p.open('rb') as fh:
            data = fh.read(2 * 1024 ** 2 + 1)
        if len(data) > 2 * 1024 ** 2:
            return [f'{label}: concurrent size change']
        return [] if hashlib.sha256(data).hexdigest() == expected else [f'{label}: hash mismatch']
    except OSError as exc:
        return [f'{label}: unavailable ({exc})']


def launch_errors(data: dict[str, Any], project_root: Path | None = None, now: datetime | None = None) -> list[str]:
    errors = structural_errors(data)
    if errors:
        return errors
    now = now or datetime.now(timezone.utc)
    if data['status'] != 'FROZEN': errors.append('contract is not FROZEN')
    if not data['execution_enabled']: errors.append('execution_enabled is false')
    if data['authority']['approval_scope'] != 'BOUNDED_STAGE_APPROVED' or not data['authority']['resource_approval_record']:
        errors.append('bounded stage resource approval is absent')
    if data['novelty']['verdict'] != 'DISTINCT_TESTABLE_CANDIDATE': errors.append('novelty admission unresolved/not distinct')
    if not data['inputs'] or any(x['status'] != 'HASH_VERIFIED' or not x['path'] or not x['sha256'] for x in data['inputs']):
        errors.append('one or more immutable inputs are unbound/unverified')
    design = data['design']
    if not design['confirm_sealed']: errors.append('confirm pool is not sealed')
    for k in ['primary_estimand','inference_plan','baseline_qualification_record']:
        if not design[k]: errors.append(f'design.{k} is missing')
    budget = data['budget']
    if budget['limits_are_proposals']: errors.append('budget is still a proposal')
    for k in ['active_seconds','controls','physics_steps','policy_queries','teacher_queries','teacher_nfe','optimizer_updates','window_presentations','output_bytes','min_free_bytes']:
        if budget[k] is None: errors.append(f'budget.{k} is unbounded')
    for k in ['active_seconds','output_bytes','min_free_bytes']:
        if budget[k] is not None and budget[k] <= 0: errors.append(f'budget.{k} must be positive')
    resources = data['resources']
    for k in ['owner_id','lease_id','hardware','precision','physical_storage_id']:
        if not resources[k]: errors.append(f'resources.{k} is missing')
    if resources['existing_worker_conflict'] is not False: errors.append('existing worker conflict unresolved')
    if resources['provider_release_known'] is not True: errors.append('provider/resource ownership unresolved')
    if resources['free_bytes'] is None or budget['min_free_bytes'] is None or budget['output_bytes'] is None:
        errors.append('storage capacity unbound')
    elif resources['free_bytes'] < budget['min_free_bytes'] + budget['output_bytes']:
        errors.append('physical storage cannot retain reserve plus maximum new output')
    try:
        observed, expires, deadline = (_utc(resources['observed_at_utc']), _utc(resources['expires_at_utc']), _utc(budget['wall_deadline_utc']))
        if observed > now or (now - observed).total_seconds() > 3600: errors.append('resource observation is future/stale (1h documentary limit)')
        if expires <= now or deadline <= now: errors.append('resource lease or wall deadline expired')
        if deadline > expires: errors.append('wall deadline exceeds resource lease')
    except (TypeError, ValueError) as exc:
        errors.append(f'resource times unbound/invalid: {exc}')
    if not all(data['validations'][k] for k in ['code_qualified','restore_qualified','action_interface_qualified','truth_leakage_test_passed']):
        errors.append('engineering qualification not complete')
    if not data['stopping']['stop_file']: errors.append('STOP path not bound')
    if project_root is None:
        errors.append('--project-root is required for documentary receipt checks')
    else:
        root = project_root.resolve()
        refs=[(data['source']['working_tree_manifest'],data['source']['manifest_sha256'],'working tree'),
              (data['novelty']['review_path'],data['novelty']['review_sha256'],'novelty'),
              (design['split_manifest'],design['split_manifest_sha256'],'split'),
              (resources['proof_path'],resources['proof_sha256'],'resource'),
              (data['validations']['qualification_receipt'],data['validations']['receipt_sha256'],'qualification')]
        for path, digest, name in refs:
            errors.extend(_receipt(root,path,digest,name))
        stop=data['stopping']['stop_file']
        if stop:
            rel=Path(stop)
            target=(root/rel).resolve()
            if rel.is_absolute() or '..' in rel.parts or not target.is_relative_to(root): errors.append('STOP path unsafe')
            elif target.exists(): errors.append('STOP file exists: do not launch')
    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('contract', type=Path)
    ap.add_argument('--mode', choices=['structural','launch'], default='structural')
    ap.add_argument('--project-root', type=Path)
    args=ap.parse_args()
    try:
        data=json.loads(args.contract.read_text(encoding='utf-8'))
        errors=structural_errors(data) if args.mode=='structural' else launch_errors(data,args.project_root)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        errors=[f'INVALID_CONTRACT: {exc}']
    print(json.dumps({'mode':args.mode,'status':'BLOCKED' if errors else 'DOCUMENT_CHECKS_PASS_NOT_AUTHORIZATION',
                      'errors':errors,'runtime_admission_still_required':True},ensure_ascii=False,indent=2))
    return 2 if errors else 0


if __name__ == '__main__':
    raise SystemExit(main())
