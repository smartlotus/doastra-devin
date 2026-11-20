"""Read-only diagnostic: report cached array shapes per registered-cell episode."""
import hashlib
import json
import pathlib
import sys

sys.path.insert(0, r'C:\Users\28389\Desktop\doastraforgpt')
import numpy as np  # noqa: E402

ROOT = pathlib.Path(r'C:\Users\28389\Desktop\doastraforgpt')
CELLS = ('home', 'target_x_m020', 'target_x_p020', 'target_y_m020', 'target_y_p020')
ds = json.loads((ROOT / 'runs/campaign_20260906_133552_3b44e6f2/expert_collection/'
                 'dataset.json').read_text(encoding='utf-8-sig'))
rows = [r for r in ds['episodes'] if r['split'] == 'train' and r['cell'] in CELLS]
print('train episodes in cells:', len(rows))
bad = 0
for r in rows:
    key = hashlib.sha256(json.dumps({'source': r['sha256'], 'schema': 'student-cache-v1'},
                                    sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    folder = ROOT / 'data/student_cache' / key
    shapes = {}
    for name in ('cam_top', 'cam_side', 'joint_state', 'action_xy'):
        with open(folder / f'{name}.npy', 'rb') as stream:
            version = np.lib.format.read_magic(stream)
            shape, _fortran, _dtype = np.lib.format._read_array_header(stream, version)
        shapes[name] = shape
    mismatch = (shapes['cam_top'][0] != r['frames'] or shapes['cam_side'][0] != r['frames'])
    if mismatch:
        bad += 1
    print(f"{r['id'][:12]} cell={r['cell']:16s} frames={r['frames']:4d} "
          f"top={shapes['cam_top']} side={shapes['cam_side']} "
          f"state={shapes['joint_state']} act={shapes['action_xy']}"
          f"{'  <-- FRAME COUNT MISMATCH' if mismatch else ''}")
print('mismatched episodes:', bad, 'of', len(rows))
