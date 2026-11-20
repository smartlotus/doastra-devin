"""Inventory a bounded set of historical human controls; never copy, move or delete."""
import json
from pathlib import Path

from manipulation_lab.storage import ROOT, PROJECT, file_hash


def main():
    names = ['Start_C3_Home_Pilot.bat', 'Start_C3_R1_Contract.bat', 'Start_C3_R2_Contract.bat',
             'Start_C3_R3_Contract.bat', 'Start_C4_Dose_Matrix.bat', 'Start_M1_Exposure_10k.bat',
             'Start_M1_Exposure_Ladder.bat', 'Start_M1_Motion_Balanced.bat', 'Start_R3_C6_Combined.bat',
             '发车S0.bat', '发车S1.bat', '发车S2.bat']
    sources = [PROJECT / 'README.md', ROOT / 'README.md', ROOT / 'plans/LATEST.md',
               PROJECT / 'webhelp/CUBEPLACE_BRANCH_AND_WORKSPACE_PLAN_20261009.md',
               PROJECT / 'reports/cubeplace_support_20261009/RESULT_REPORT.md']
    index_text = {p: p.read_text(encoding='utf-8-sig') for p in sources}
    rows = []
    for name in names:
        path = ROOT / name
        if path.is_symlink() or (hasattr(path, 'is_junction') and path.is_junction()):
            raise ValueError('Refusing redirected management candidate')
        if not path.is_file():
            continue
        rows.append({'old_path': path.relative_to(PROJECT).as_posix(),
                     'proposed_path': 'archive/manual_controls/cubeplace_historical/' + name,
                     'category': 'historical_manual_operation',
                     'reason': 'Outside the registered CP1–CP4 control-memory comparison; retain as historical provenance',
                     'source_sha256': file_hash(path), 'size': path.stat().st_size,
                     'referenced_by': [p.relative_to(PROJECT).as_posix() for p, text in index_text.items() if name in text],
                     'reference_scope': 'five current human entrypoints only; external shortcuts and frozen references not exhaustively checked',
                     'protection': 'retain original; dependencies/shortcut compatibility remain needs_review',
                     'active_owner': 'not established by this file inventory; no write permitted',
                     'action': 'index_only', 'result': 'DRY_RUN_NO_FILES_MOVED',
                     'rollback': 'No filesystem mutation to reverse; discard candidate proposal only'})
    output = PROJECT / 'reports/cubeplace_support_20261009/MANAGEMENT_DRY_RUN.json'
    output.write_text(json.dumps({'scope': 'bounded historical manual controls', 'physical_migration_authorized': False,
                                 'needs_review': True, 'candidates': rows}, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'count': len(rows), 'output': str(output), 'moved': 0}))


if __name__ == '__main__':
    main()
