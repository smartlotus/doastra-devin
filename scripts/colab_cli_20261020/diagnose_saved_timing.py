"""One read-only pass over the existing qualification fixture. No native imports."""
from collections import Counter
from pathlib import Path
import hashlib
import io
import json
import sys
import tarfile
import time
import xml.etree.ElementTree as ET
import numpy as np

from research.matched_labeler.packet import decode, fingerprint
from research.pusht_pool_a160_20261021_v1.common import read, require, write

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT/'.runtime/pusht_pool_a160_20261021_v1/package_revision003'
REPORT = ROOT/'reports/pusht_pool_a160_20261021_v1/attempt002/FULL_TIMING_DIAGNOSIS.json'


def run():
    require(not REPORT.exists(), 'Do not overwrite/repeat the recorded fixed-fixture analysis')
    began = time.monotonic()
    deadline = began+120
    c = read(ROOT/'plans/pusht_pool_a160_20261021_v1/CONTRACT.json')
    source = PACKAGE/'qualification_fixture.tar'
    require(source.stat().st_size <= 64*1024**2, 'Frozen offline input cap64MiB')
    raw = source.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == c['compatibility']['fixture_sha256'], 'Fixture changed')
    arm = ET.parse(PACKAGE/'scene/so_arm100_leader.xml')
    scene = ET.parse(PACKAGE/'scene/human_env.xml')
    joints = arm.findall('.//worldbody//joint')
    free = scene.findall('.//worldbody//freejoint')
    require([j.get('name') for j in joints] == ['Rotation','Pitch','Elbow','Wrist_Pitch','Wrist_Roll','Jaw']
            and len(free) == 1 and free[0].get('name') == 'object_joint', 'Frozen qpos/qvel layout differs')
    # Euler is the MuJoCo default when no explicit integrator is set. The
    # translation identity below is checked against every archived stepped frame.
    require(all(o.get('integrator', 'Euler') == 'Euler' for t in (arm, scene)
                for o in t.findall('.//option')), 'This analysis assumes the frozen Euler integrator')
    require(all(o.get('timestep', '.002') == '.002' for t in (arm, scene)
                for o in t.findall('.//option')), 'Frozen 0.002s physics timestep differs')
    records = []
    kinds, names = Counter(), set()
    def inspect_tree(node):
        kinds[node['kind']] += 1
        if node['kind'] == 'dict':
            names.update(node['items'])
            for v in node['items'].values(): inspect_tree(v)
        elif node['kind'] in ('list','tuple','deque'):
            for v in node['items']: inspect_tree(v)
    with tarfile.open(fileobj=io.BytesIO(raw)) as tf:
        members = tf.getmembers()
        require(len({m.name for m in members}) == len(members) and all(m.isfile() for m in members),
                'Duplicate/special fixture members')
        metadata = {}
        for m in members:
            require(time.monotonic() < deadline, 'Offline120s wall cap')
            if m.name.endswith('.json'):
                value = json.load(tf.extractfile(m)); metadata[m.name] = value
                if 'tree' in value: inspect_tree(value['tree'])
        for frame in range(50):
            require(time.monotonic() < deadline, 'Offline120s wall cap')
            stem = 'unit_0_initial' if frame == 0 else 'steps/unit_0_'+str(frame).zfill(4)
            m = metadata[stem+'.json']; packed = tf.extractfile(stem+'.npz').read()
            require(hashlib.sha256(packed).hexdigest() == m['archive_sha256'], 'Frame NPZ changed')
            with np.load(io.BytesIO(packed), allow_pickle=False) as z:
                require(sum(z[k].nbytes for k in z.files) <= 8*1024**2, 'Per-frame decoded8MiB bound')
                arrays = {k:z[k] for k in z.files}
            require(fingerprint(m['tree'], arrays) == m['fingerprint'], 'Frame packet tree/array mismatch')
            value = decode(m['tree'], arrays); s = value['state']
            require(s['qpos'].shape == (13,) and s['qvel'].shape == (12,), 'Saved scalar/freejoint layout differs')
            delta = s['qpos'][6:8]-s['block_xy']
            prediction = .002*s['qvel'][6:8]
            residual = delta-prediction
            records.append(dict(frame=frame, time=s['time'], qpos_xy=s['qpos'][6:8].tolist(),
                saved_derived_xy=np.asarray(s['block_xy']).tolist(), delta_m=delta.tolist(),
                qvel_times_dt_m=prediction.tolist(), max_abs_delta_m=float(np.max(np.abs(delta))),
                max_abs_prediction_residual_m=float(np.max(np.abs(residual))),
                within_1e_12_m=bool(np.max(np.abs(residual)) <= 1e-12),
                rgb_sha256={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in value['pixels'].items()}))
    require('mujoco' not in sys.modules and 'torch' not in sys.modules, 'Native/model imports forbidden')
    stepped = records[1:]
    result = dict(status='OFFLINE_TIMING_PREDICTION_CHECK_COMPLETE',
        input_sha256=c['compatibility']['fixture_sha256'], input_bytes=len(raw),
        budget=dict(wall_seconds=120,input_bytes=64*1024**2,decoded_frame_bytes=8*1024**2),
        elapsed_seconds=time.monotonic()-began, frames=records,
        stepped_frames=49,initial_derived_delta_m=records[0]['max_abs_delta_m'],
        stepped_prediction_matches=sum(r['within_1e_12_m'] for r in stepped),
        maximum_stepped_residual_m=max(r['max_abs_prediction_residual_m'] for r in stepped),
        maximum_stepped_delta_m=max(r['max_abs_delta_m'] for r in stepped),
        packet_tree_kind_counts=dict(kinds),
        suspicious_snapshot_field_names=sorted(k for k in names if any(t in k.lower()
            for t in ('pickle','getstate','mjdata','full_data'))),
        archive_suffix_counts=dict(Counter(Path(m.name).suffix for m in members)),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        new_native_calls=0,new_physics_steps=0,new_renders=0,formal_updates=0,
        inference='SUPPORTS_LAST_SUBSTEP_DERIVED_STATE_LAG' if all(r['within_1e_12_m'] for r in stepped)
                  and records[0]['max_abs_delta_m'] == 0 else 'UNRESOLVED_OR_COUNTEREVIDENCE',
        full_mjdata_evidence='No explicit full snapshot is established by field names and packet kinds; '
            'the frozen packet writer and stored schema must also be reviewed. No pickle is executed.',
        compatibility_gate='FAIL_UNCHANGED_RGB_REPRODUCTION_NOT_TESTED',
        limitation='Translation timing prediction only; not a newVM/native reproduction, '
            'student result, or proof that no additional rendering difference exists.')
    write(REPORT,result)
    print(json.dumps({k:v for k,v in result.items() if k != 'frames'},indent=2))


if __name__ == '__main__': run()
