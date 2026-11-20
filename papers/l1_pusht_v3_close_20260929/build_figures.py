"""Render this paper's figures from the accepted analysis tables, using the one existing renderer.

Why a wrapper instead of a second copy of the plotting code: two renderers drift, and a figure that
drifts from the table it is supposed to show is the failure mode this whole campaign is about. The
canonical renderer stays at
`research/audits/visual_shift_repair_20260928/build_v3_figures.py`; this script binds the table copies
in `_build/` to the hashes recorded in the accepted package, runs it, and relocates the results.

Refuses to overwrite existing figures unless `--force`. No image generation, no added data, nothing
redrawn that is not in a table.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parents[1]
ACCEPTED = ROOT / 'reports/l1_visual_shift/identity_80de56e3de9b/final_analysis_r2'
RENDERER = ROOT / 'research/audits/visual_shift_repair_20260928/build_v3_figures.py'
REQUIRED = ('FULL_CONDITION_TABLE.csv', 'DECISION.json', 'COST_LEDGER.json')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bind_tables():
    """Fail loudly if a table in _build/ is not the accepted version, byte for byte."""
    accepted = json.loads((ACCEPTED / 'OUTPUT_HASHES.json').read_text(encoding='utf-8'))['files']
    bindings = {}
    for name in REQUIRED + ('CELL_COUNTS.csv', 'PAIRED_EFFECTS.csv'):
        local = PAPER / '_build' / name
        if not local.exists():
            raise SystemExit(f'missing table copy: {local}')
        digest = sha256(local)
        key = name if name in accepted else None
        if key is None:
            raise SystemExit(f'{name} is not covered by the accepted OUTPUT_HASHES.json')
        if digest != accepted[key]:
            raise SystemExit(f'{name} differs from the accepted package: '
                             f'local {digest[:16]} accepted {accepted[key][:16]}')
        bindings[name] = digest
    # also bind the renderer itself, so a later edit to it cannot silently change this paper
    bindings['build_v3_figures.py'] = sha256(RENDERER)
    return bindings


def load_renderer():
    spec = importlib.util.spec_from_file_location('l1_v3_figure_renderer', RENDERER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def relocate(built, force):
    moved = []
    for source in sorted(built.rglob('*')):
        if not source.is_file():
            continue
        relative = source.relative_to(built)
        if relative.parts[0] not in ('figures', 'figure_data'):
            continue
        destination = PAPER / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists() and force:
            destination.unlink()
        elif destination.exists():
            raise SystemExit(f'{destination} exists; pass --force to replace it')
        shutil.move(str(source), str(destination))
        moved.append(str(relative))
    for name in ('figures', 'figure_data'):
        emptied = built / name
        if emptied.is_dir() and not any(emptied.iterdir()):
            emptied.rmdir()
    return moved


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--force', action='store_true',
                        help='replace existing figures in this paper directory')
    args = parser.parse_args(argv)

    bindings = bind_tables()
    renderer = load_renderer()
    staging = PAPER / '_build'
    prior = {p.name: sha256(p) for p in (PAPER / 'figure_data').glob('*.csv')}
    result = renderer.main(['--analysis', str(staging)])
    if result != 0:
        raise SystemExit('the canonical renderer reported failure')
    moved = relocate(staging, args.force)
    # the renderer drops a FIGURE_HASHES.json next to its --analysis directory; this paper records
    # its own hashes in FIGURE_BUILD.json, so _build/ is kept to the table copies only
    (staging / 'FIGURE_HASHES.json').unlink(missing_ok=True)
    strays = sorted(p.name for p in staging.iterdir()
                    if p.is_file() and p.name not in REQUIRED
                    + ('CELL_COUNTS.csv', 'PAIRED_EFFECTS.csv'))
    leftovers = sorted(p.name for p in staging.iterdir() if p.is_dir())
    if strays or leftovers:
        raise SystemExit(f'unexpected content left in _build/: files={strays} dirs={leftovers}')

    drift = []
    for name, digest in prior.items():
        path = PAPER / 'figure_data' / name
        if not path.exists() or sha256(path) != digest:
            drift.append(name)

    manifest = {'schema': 'l1-paper-figure-build-v1',
                'renderer': str(RENDERER.relative_to(ROOT)).replace('\\', '/'),
                'renderer_sha256': bindings['build_v3_figures.py'],
                'inputs_bound_to_accepted_package': {k: v for k, v in bindings.items()
                                                     if k != 'build_v3_figures.py'},
                'moved': sorted(moved),
                'figure_hashes': {p.name: sha256(p)
                                  for p in sorted((PAPER / 'figures').glob('*.png'))},
                'figure_data_hashes': {p.name: sha256(p)
                                       for p in sorted((PAPER / 'figure_data').glob('*.csv'))},
                'determinism': ('reproduced the previously committed figure_data byte for byte'
                                if not drift and prior else
                                ('first build in this directory' if not prior else
                                 f'drifted: {drift}')),
                'no_image_generation': True}
    (PAPER / 'FIGURE_BUILD.json').write_text(json.dumps(manifest, indent=2) + '\n',
                                             encoding='utf-8')
    print(json.dumps({'moved': sorted(moved), 'determinism': manifest['determinism'],
                      'figures': manifest['figure_hashes']}, indent=2))
    if drift:
        raise SystemExit('rebuild did not reproduce the committed figure_data')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
