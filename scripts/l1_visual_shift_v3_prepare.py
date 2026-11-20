"""Freeze the corrected v3 protocol on CPU: scoped statistics bundle, derived config, manifests.

This starts nothing.  It writes three new artifacts and refuses to overwrite anything different:

1. the 24-ID scoped statistics bundle (`research.generalization.scoped_stats`);
2. `configs/generalization/l1_visual_shift_v3.json`, derived from the frozen v1 config plus only the
   declared changes;
3. `runs/l1_visual_shift_<v3 digest>/FREEZE.json` plus the job and cell manifests.

Run it again after any source edit and it will report the digest change instead of rewriting history.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _key, _value in {'HF_HOME': '.runtime/cache/hf', 'HF_HUB_CACHE': '.runtime/cache/hf/hub',
                     'HF_DATASETS_CACHE': '.runtime/cache/datasets',
                     'TORCH_HOME': '.runtime/cache/torch', 'XDG_CACHE_HOME': '.runtime/cache',
                     'TEMP': '.runtime/tmp', 'TMP': '.runtime/tmp', 'TMPDIR': '.runtime/tmp',
                     'MPLCONFIGDIR': '.runtime/matplotlib', 'HF_HUB_OFFLINE': '1',
                     'HF_DATASETS_OFFLINE': '1', 'PYTHONDONTWRITEBYTECODE': '1',
                     'PYTHONNOUSERSITE': '1', 'PYTHONUTF8': '1'}.items():
    os.environ.setdefault(_key, _value if _value == '1' else str(ROOT / _value))

sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))

from research.generalization import scoped_stats, visual_shift_v3 as v3  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-bundle',
                        default=str(ROOT / 'runs/student_campaign_20260910_095428_89133ce2'
                                    '/prepare/bundle.json'))
    parser.add_argument('--config', default=str(ROOT / 'configs/generalization'
                                                '/l1_visual_shift_v3.json'))
    parser.add_argument('--report', default=str(ROOT / 'reports/l1_visual_shift'
                                                '/V3_PREPARE_RECEIPT.json'))
    args = parser.parse_args(argv)

    v1_config = v3.read_json(ROOT / v3.V1_CONFIG)
    ids = sorted(v1_config['data']['training_ids'])

    bundle_path = ROOT / v3.SCOPED_BUNDLE
    bundle_path, bundle = scoped_stats.build_scoped_bundle(args.source_bundle, ids, bundle_path)
    verification = scoped_stats.verify_scoped_bundle(bundle_path)

    config_path = Path(args.config)
    config = v3.derive_config(v1_config, scoped_bundle_sha256=v3.sha256(bundle_path))
    v3.validate(config)
    if config_path.exists():
        existing = v3.read_json(config_path)
        if existing != config:
            raised = 'frozen v3 configuration differs from the derived one; not overwriting'
            raise SystemExit(raised)
    else:
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')

    digest = v3.protocol_digest(config)
    run_root = ROOT / 'runs' / f'l1_visual_shift_{digest[:12]}'
    summary, jobs, cells = v3.freeze(run_root, config, bundle_path)

    receipt = {'schema': 'l1-visual-shift-v3-prepare-receipt-v1',
               'protocol_digest': digest, 'digest12': digest[:12],
               'run': str(run_root), 'config': str(config_path),
               'config_sha256': v3.sha256(config_path),
               'scoped_bundle': str(bundle_path),
               'scoped_bundle_sha256': v3.sha256(bundle_path),
               'statistics_verification': verification,
               'training_jobs': len(jobs), 'evaluation_cells': len(cells),
               'optimizer_seeds': config['optimizer_seeds'],
               'evaluation_windows': [[w['seed_base'], w['seed_base'] + w['count'] - 1]
                                      for w in config['evaluation_windows']],
               'checkpoint_rule': config['training']['checkpoint_selection']['rule'],
               'source_hashes': v3.source_hashes(),
               'execution_enabled': False,
               'next_allowed_action': 'review the digest and request a scoped launch instruction; '
                                      'this receipt authorizes nothing'}
    report = Path(args.report)
    report.parent.mkdir(parents=True, exist_ok=True)
    if report.exists() and v3.read_json(report) != receipt:
        raise SystemExit(f'{report} already holds a different v3 receipt')
    report.write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: receipt[k] for k in
                      ('protocol_digest', 'digest12', 'run', 'scoped_bundle', 'training_jobs',
                       'evaluation_cells', 'checkpoint_rule', 'statistics_verification')}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
