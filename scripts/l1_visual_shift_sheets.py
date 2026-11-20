"""Tile the border fixtures into labelled contact sheets: original + four extreme offsets.

One sheet per (demo, camera, frame) so a reviewer sees the shift effect side by side. Writes into
a contact_sheets/ subfolder beside the fixtures and prints the sheet paths. Read-only on fixtures.
"""
from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'reports/l1_visual_shift/admission_20260928_114152/border_fixtures'
VARIANTS = ['original', 'dy-8_dx-8', 'dy-8_dx+8', 'dy+8_dx-8', 'dy+8_dx+8']
LABELS = ['original', 'dy-8 dx-8', 'dy-8 dx+8', 'dy+8 dx-8', 'dy+8 dx+8']


def main():
    out = FIXTURES.parent / 'contact_sheets'
    out.mkdir(exist_ok=True)
    demos = sorted({p.name.split('_cam_')[0] for p in FIXTURES.glob('*.png')})
    written = []
    for demo in demos:
        for camera in ('cam_top', 'cam_side'):
            for frame in ('first', 'middle', 'last'):
                stem = f'{demo}_{camera}_{frame}'
                source = next(FIXTURES.glob(f'{stem}*_original.png'))
                index = source.name[len(stem):].replace('_original.png', '')
                panels = []
                for variant in VARIANTS:
                    path = FIXTURES / f'{stem}{index}_{variant}.png'
                    if not path.is_file():
                        raise SystemExit(f'missing fixture: {path.name}')
                    panels.append(Image.open(path).convert('RGB'))
                w, h = panels[0].size
                bar = 22
                sheet = Image.new('RGB', (w * len(panels) + (len(panels) - 1) * 4,
                                          h + bar), (24, 24, 24))
                draw = ImageDraw.Draw(sheet)
                for i, (panel, label) in enumerate(zip(panels, LABELS)):
                    x = i * (w + 4)
                    sheet.paste(panel, (x, bar))
                    draw.text((x + 4, 4), f'{label}  [{stem}{index}]', fill=(240, 240, 240))
                target = out / f'{stem}{index}.png'
                sheet.save(target)
                written.append(target.name)
    print(f'{len(written)} contact sheets in {out}')
    for name in written:
        print(name)
    return 0


if __name__ == '__main__':
    sys.exit(main())
