"""Compare retained reset-only scalar measurements with the projected poses."""
import base64
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(body):
    return hashlib.sha256(body).hexdigest()


def raw(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()


def target_yaw(xml):
    node = ET.fromstring(xml).find("worldbody/body[@name='T_sign']")
    require(node is not None and not (set(node.attrib) & {'euler','axisangle','xyaxes','zaxis'}), 'Target rotation representation differs')
    w, x, y, z = map(float, node.attrib.get('quat', '1 0 0 0').split())
    require(x == y == 0 and math.hypot(w,z) > 0, 'Planar target quaternion required')
    return 2 * math.atan2(z, w)


def worker(site, work, pins):
    sys.path.insert(0, str(site))
    import numpy as np
    require(np.__version__ == '2.2.6' and Path(np.__file__).resolve().is_relative_to(site.resolve()), 'Pinned NumPy required')
    sys.path.insert(0, str(work))
    from frozen_rng_cpu import exact_file
    from reset_configuration_cpu import projection
    asset = pins['rng_parent']
    source = exact_file(asset['file']['name'], asset['file'], asset['run_id'])
    xml = json.loads(source.read_bytes())['scene_xml']
    require(sha(xml.encode()) == pins['scene_sha256'], 'Exact scene required')
    yaw = target_yaw(xml)
    table = []
    pools = []
    for family in pins['families']:
        body = base64.b64decode(family['data'], validate=True)
        require(sha(body) == family['sha256'], 'Frozen reset metadata differs')
        registered = json.loads(body)
        accepted = registered.get('resets', [])
        rejected = registered['substituted']
        require(registered['count'] == family['accepted_count'] and len(rejected) == family['rejected_count'], 'Reset denominator differs')
        require(len(accepted) in (0,registered['count']) and len(accepted) == family['retained_accepted_count'], 'Accepted reset metadata differs')
        recorded_seeds = set()
        mismatches = 0
        for rows, selected, dxy_key, angle_key in ((accepted,True,'initial_dxy','initial_yaw_error_deg'),
                                                   (rejected,False,'dxy','yaw_error_deg')):
            for row in rows:
                seed = row['seed']
                require(type(seed) is int and family['low'] <= seed <= family['high'] and seed not in recorded_seeds, 'Reset seed scope differs')
                recorded_seeds.add(seed)
                pose = projection(seed, xml)
                qpos, target = pose['qpos'], pose['target_body_position']
                block_yaw = 2 * math.atan2(qpos[12],qpos[9])
                distance = math.hypot(qpos[6]-target[0],qpos[7]-target[1])
                angle = abs(math.degrees(math.atan2(math.sin(block_yaw-yaw),math.cos(block_yaw-yaw))))
                observed_dxy, observed_angle = row[dxy_key], row[angle_key]
                require(all(type(x) in (int,float) and math.isfinite(x) and x>=0 for x in (observed_dxy,observed_angle)), 'Invalid recorded initial scalar')
                dxy_error = abs(distance-observed_dxy)
                angle_error = abs(angle-observed_angle)
                compatible = dxy_error <= .00005+1e-12 and angle_error <= .005+1e-12
                mismatches += not compatible
                table.append(dict(family=family['id'],seed=seed,selected_by_original_reset_filter=selected,
                    original_distance_m=observed_dxy,original_yaw_error_deg=observed_angle,
                    projected_distance_m=distance,projected_yaw_error_deg=angle,
                    distance_difference_m=dxy_error,yaw_error_difference_deg=angle_error,rounding_compatible=compatible))
        pools.append(dict(id=family['id'],recorded=len(recorded_seeds),missing_selected=registered['count']-len(accepted),mismatches=mismatches))
    payload = raw(dict(schema='ab-a-original-reset-scalar-comparison-v1',rows=table))
    require(len(payload) <= 128*1024, 'Legacy comparison table bound exceeded')
    (work/'SCALAR_COMPARISONS.json').write_bytes(payload)
    return dict(status='LEGACY_RESET_SCALARS_COMPARED',families=pools,compared_rows=len(table),
        missing_selected_rows=sum(row['missing_selected'] for row in pools),mismatches=sum(row['mismatches'] for row in pools),
        maximum_distance_difference_m=max(row['distance_difference_m'] for row in table),
        maximum_yaw_difference_deg=max(row['yaw_error_difference_deg'] for row in table),
        comparisons=dict(bytes=len(payload),sha256=sha(payload)),comparison_scope='Rounded initial scalars only',
        exact_physical_identity_verified=False,formal_inputs_pinned=False,native_calls=0,model_loads=0,
        policy_queries=0,optimizer_updates=0,new_Y_labels=0,automatic_replay=False)


def run(work,pins,deadline):
    from frozen_rng_cpu import exact_file, unpack_numpy
    require(Path.cwd().resolve() == Path('/kaggle/working'), 'Cloud working directory required')
    manifest = exact_file('manifest.json', pins['training_manifest'])
    asset = pins['numpy_asset']
    body = (manifest.parent/asset['path']).read_bytes()
    require(sha(body) == asset['sha256'] and len(body) == asset['bytes'], 'Pinned NumPy wheel differs')
    with tempfile.TemporaryDirectory(prefix='legacy-scalar-numpy-') as temporary:
        site = Path(temporary)/'site'
        site.mkdir()
        unpack_numpy(body,site)
        result = subprocess.run([sys.executable,'-I','-B',str(work/'legacy_scalar_cpu.py'),'--worker',str(site),str(work)],
            capture_output=True,timeout=max(1,min(70,deadline-time.monotonic())))
        require(result.returncode == 0, 'Isolated scalar audit failed: '+result.stderr.decode(errors='replace')[-500:])
    return json.loads((work/'SCALAR_AUDIT.json').read_bytes())


if __name__ == '__main__':
    require(sys.argv[1] == '--worker', 'Explicit isolated worker required')
    site,work = map(Path,sys.argv[2:])
    result = worker(site,work,json.loads((work/'INPUTS.json').read_bytes()))
    (work/'SCALAR_AUDIT.json').write_bytes(raw(result))
