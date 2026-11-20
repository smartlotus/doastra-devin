"""Freeze a new Linux-only producer package from audited scientific functions."""
from pathlib import Path
import ast
import hashlib
import json
import shutil
import tarfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PLAN = ROOT/'plans/pusht_round2_20261020_v1'
REPORT = ROOT/'reports/pusht_round2_20261020_v1'
BUNDLE = ROOT/'.runtime/pusht_round2_20261020_v1/bundle'


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf8') as f: json.dump(value,f,indent=2)


def selected(source, names):
    text = Path(source).read_text(encoding='utf-8-sig')
    nodes = {n.name:n for n in ast.parse(text).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    if not set(names) <= nodes.keys(): raise ValueError('Missing required scientific function')
    return '\n\n'.join(ast.get_source_segment(text,nodes[name]) for name in names)+'\n'


def main():
    if BUNDLE.exists() or (PLAN/'ROUND2_CONTRACT.json').exists():
        raise FileExistsError('Keep the existing frozen package; do not rebuild it silently')
    package=BUNDLE/'pusht_r2'; package.mkdir(parents=True)
    (package/'__init__.py').write_text('')
    originals = [ROOT/'src/spatial/expert.py',ROOT/'research/p3a_integration_r1/world.py',
                 ROOT/'research/p3a_integration_r1/collection.py',
                 ROOT/'research/privileged_native_cut/geometry.py',
                 ROOT/'research/standard_reset_labeler/rules.py',ROOT/'research/matched_labeler/packet.py']
    primitive_names=['expert_config','pose_cost','contact_primitives','interpolate_path','route_primitive']
    (package/'primitives.py').write_text('import math\nimport numpy as np\n'+selected(originals[0],primitive_names))
    geometry=originals[3].read_text().replace('from spatial.expert import','from .primitives import')
    (package/'geometry.py').write_text(geometry)
    world=originals[1].read_text()
    first=world.index('        dll_path='); last=world.index('        self.copy_function=',first)
    replacement='''        import os
        dll_path=str((Path(mj.__file__).parent/'libmujoco.so.3.3.7').resolve())
        maps=Path('/proc/self/maps').read_text()
        if dll_path not in maps: raise ValueError('Pinned MuJoCo Linux library not already loaded')
        self.library=ctypes.CDLL(dll_path,mode=os.RTLD_NOLOAD|os.RTLD_LOCAL)
        if not self.library._handle: raise ValueError('Could not bind the already loaded Linux ABI')
'''
    world=world[:first]+replacement+world[last:]
    old_class=next(n for n in ast.parse(originals[1].read_text()).body if isinstance(n,ast.ClassDef))
    new_class=next(n for n in ast.parse(world).body if isinstance(n,ast.ClassDef))
    unchanged=[]
    for a,b in zip(old_class.body,new_class.body):
        if isinstance(a,ast.FunctionDef) and a.name!='__init__':
            assert ast.dump(a,include_attributes=False)==ast.dump(b,include_attributes=False)
            unchanged.append(a.name)
    (package/'world.py').write_text(world)
    text=selected(originals[2],['joint','collect_attempt'])
    text=text.replace('from research.privileged_native_cut import geometry','from . import geometry')
    text=text.replace('from spatial.expert import expert_config','from .primitives import expert_config')
    prefix='import hashlib\nimport numpy as np\nfrom .support import write\nfrom .rules import TaskHold,replay_errors\n'
    (package/'attempt.py').write_text(prefix+text)
    for src,name in ((originals[4],'rules.py'),(originals[5],'packet.py'),(HERE/'support.py','support.py'),(HERE/'worker.py','worker.py')):
        shutil.copyfile(src,package/name)
    old=json.loads((ROOT/'plans/20261020_standard_reset_labeler_v2a/CONTRACT.json').read_text(encoding='utf-8-sig'))
    scene=Path(old['scene']); asset_root=scene.parent
    scene_files={scene,asset_root/'LICENSE'}
    queue=[scene]
    while queue:
        xml=queue.pop(); tree=ET.parse(xml)
        meshdir=next((n.get('meshdir','') for n in tree.iter('compiler')), '')
        for node in tree.iter():
            filename=node.get('file')
            if not filename: continue
            path=xml.parent/(meshdir if node.tag=='mesh' else '')/filename
            path=path.resolve(); path.relative_to(asset_root.resolve())
            if not path.is_file(): raise FileNotFoundError(path)
            if path not in scene_files and node.tag=='include': queue.append(path)
            scene_files.add(path)
    for src in scene_files:
        target=BUNDLE/'scene'/src.relative_to(asset_root)
        target.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(src,target)
    roots=list(range(2036103000,2036103128)); holdout=list(range(2036103200,2036103248))
    units=[dict(ordinal=i,key=f'{seed}|'+('home' if i%2==0 else 'target_x_p030'),root=seed,
                condition='home' if i%2==0 else 'target_x_p030',delta=[0.,0.] if i%2==0 else [.03,0.])
           for i,seed in enumerate(roots)]
    c=dict(schema='pusht-round2-linux-cohort-v1',authority='USER_20261020_MAINLINE_NEW24_96_AND_COLAB_GPU_QUALIFICATION',
        task='PushT',source='simulation_expert',scene='scene/'+scene.name,
        conditions=['home','target_x_p030'],collection_units=units,holdout_roots=holdout,
        qualification_unit=dict(root=2036102999,key='2036102999|home',condition='home',delta=[0.,0.]),
        qualification_wall_s=1800,qualification_max_attempts=1,unit_wall_s=1800,
        collection_active_wall_s=86400,session_wall_s=21600,output_cap_bytes=16*1024**3,
        per_unit_sweeps=25,per_unit_live_cap=1000,collection_per_unit_trial_controls=25000,
        label=dict(position_m=.015,yaw_deg=5,extra_controls=10,numeric_replay=True),
        mujoco='3.3.7',numpy='2.2.6',render_backend='osmesa',pixels=[224,224,3],
        doses=[24,96],condition_counts={'24':[12,12],'96':[48,48]},optimization_seeds=[7101,7102,7103],
        updates_per_model=5000,effective_batch=16,model_count=6,
        initialization='Fresh paired per seed; engineering weights excluded',
        old_11_included=False,unknown_policy='seal_and_quarantine_no_replay_no_refund',
        selection='First48qualified_per_condition_in_registered_order;first12_are_base24',
        statistical_scope='New initial states within trained home/targetX+30 conditions; not unseen-displacement OOD',
        native_driver='Direct foreground Linux Python; no WMI, no old run resume',
        changes=['Linux loaded-library binding only in World.__init__','Standalone exact scientific functions',
                 'Compact JSON reservation/confirmation journal','Incremental packet bytes and per-unit full audit',
                 'New dataset exclusively from this Linux/render source; no Windows pixel-equivalence claim'],
        source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in originals+[HERE/'support.py',HERE/'worker.py',Path(__file__)]},
        assets=[dict(path=p.relative_to(BUNDLE).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(BUNDLE.rglob('*')) if p.is_file()])
    c['contract_id']=hashlib.sha256(json.dumps(c,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    write(BUNDLE/'ROUND2_CONTRACT.json',c); write(PLAN/'ROUND2_CONTRACT.json',c)
    write(PLAN/'ROOT_SPLITS.json',dict(train_attempts=roots,holdout=holdout,qualification=[2036102999],
        registered_metadata_collision_check='rg plans/reports JSON found no IDs in this proposed namespace before freezing',
        global_pretraining_independence='UNKNOWN',old_unknown_root_excluded=2036102112))
    write(REPORT/'PORTABILITY_DIFF.json',dict(status='SOURCE_FROZEN_NOT_NATIVE_QUALIFIED',
        unchanged_world_methods=unchanged,scientific_primitive_functions=primitive_names,
        original_scene_assets_unchanged=True,scene_assets=len(scene_files),
        native_calls=0,formal_updates=0,source_qualification='One full new Linux unit required before128-unit cohort'))
    archive=BUNDLE.parent/'pusht_round2_producer_v1.tar'
    with tarfile.open(archive,'x') as tf:
        for p in sorted(BUNDLE.rglob('*')):
            if p.is_file(): tf.add(p,arcname=p.relative_to(BUNDLE).as_posix(),recursive=False)
    descriptor=dict(archive=str(archive.relative_to(ROOT)),sha256=sha(archive),bytes=archive.stat().st_size,contract_id=c['contract_id'])
    write(REPORT/'PRODUCER_PACKAGE.json',descriptor)
    print(json.dumps(descriptor,indent=2))


if __name__=='__main__': main()
