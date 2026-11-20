#!/usr/bin/env python3
"""Bounded, read-only inventory of the project text sources named in SOURCES.json.

No imports from the research project, no model/provider/Git calls, and no replay.
Only this package's local_acceptance directory may receive a new result file.
Text hashes establish inspected bytes, not model/data readiness.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
MAX_TEXT_BYTES = 1_048_576
ALLOWED_SUFFIXES = {'.md', '.json', '.py', '.tex', '.txt', '.csv'}


def _safe_source(root: Path, relative: str) -> Path:
    rel = Path(relative)
    if rel.is_absolute() or '..' in rel.parts:
        raise ValueError('Source must be a non-traversing project-relative path')
    if rel.suffix.lower() not in ALLOWED_SUFFIXES:
        raise ValueError('Only allowlisted text extensions may be inspected')
    lower = [p.lower() for p in rel.parts]
    if any(p.startswith('.env') or p in {'credentials', 'secrets', 'tokens', '.ssh', '.git'} for p in lower):
        raise ValueError('Sensitive or unrelated source denied')
    resolved = (root / rel).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError('Source symlink escapes project root')
    return resolved


def inventory(project_root: Path, sources: list[dict[str, Any]]) -> dict[str, Any]:
    root = project_root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError('project_root is not a directory')
    rows: list[dict[str, Any]] = []
    for item in sources:
        row: dict[str, Any] = {'id': item['id'], 'relative_path': item['path']}
        try:
            p = _safe_source(root, item['path'])
            if not p.is_file():
                row['status'] = 'MISSING'
            else:
                size = p.stat().st_size
                row['size_bytes'] = size
                if size > MAX_TEXT_BYTES:
                    row['status'] = 'SKIPPED_TOO_LARGE_NOT_HASHED'
                else:
                    # Reject a concurrent size increase rather than hashing a partial file.
                    with p.open('rb') as fh:
                        data = fh.read(MAX_TEXT_BYTES + 1)
                    if len(data) > MAX_TEXT_BYTES or len(data) != size:
                        row['status'] = 'CHANGED_DURING_READ_NOT_HASHED'
                    else:
                        data.decode('utf-8-sig')
                        row.update(status='TEXT_BYTES_HASHED', sha256=hashlib.sha256(data).hexdigest())
        except (ValueError, OSError, UnicodeError) as exc:
            row.update(status='DENIED_OR_UNREADABLE', reason=str(exc))
        rows.append(row)
    gaps = sum(r['status'] != 'TEXT_BYTES_HASHED' for r in rows)
    return {
        'schema': 'ab-readonly-text-inventory-v1',
        'observed_at_utc': datetime.now(timezone.utc).isoformat(),
        'project_root': str(root),
        'status': 'READONLY_INVENTORY_WITH_GAPS' if gaps else 'READONLY_TEXT_INVENTORY_COMPLETE',
        'file_count': len(rows), 'gaps': gaps, 'rows': rows,
        'scientific_readiness': 'NOT_ESTABLISHED',
        'limits': ['No model, raw trajectory, checkpoint or provider state audit.',
                   'Each file is an observation; this is not an atomic repository snapshot.',
                   'The tool does not alter project inputs or grant execution permission.'],
    }


def write_new(report: dict[str, Any], output: Path, output_root: Path) -> None:
    allowed = output_root.resolve()
    dest = output.resolve()
    if dest == allowed or not dest.is_relative_to(allowed):
        raise ValueError('Output must be a NEW JSON file inside this package/local_acceptance/')
    if dest.suffix.lower() != '.json':
        raise ValueError('Output must end in .json')
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open('x', encoding='utf-8') as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
        fh.write('\n')


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project-root', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    try:
        sources = json.loads((PACKAGE_ROOT / 'shared/SOURCES.json').read_text(encoding='utf-8'))
        report = inventory(args.project_root, sources['project_evidence'])
        write_new(report, args.output, PACKAGE_ROOT / 'local_acceptance')
    except (ValueError, OSError, KeyError, json.JSONDecodeError) as exc:
        ap.exit(2, f'Inventory refused: {exc}\n')
    print(json.dumps({'status': report['status'], 'gaps': report['gaps'], 'output': str(args.output)}, ensure_ascii=False))
    return 0 if report['gaps'] == 0 else 2


if __name__ == '__main__':
    raise SystemExit(main())
