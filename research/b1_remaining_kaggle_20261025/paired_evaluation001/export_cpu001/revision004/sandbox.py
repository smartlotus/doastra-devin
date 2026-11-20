"""Isolated real notebook/worker bootstrap exercise; never execute scientific calls."""
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid
from unittest.mock import patch
from . import prepare

REPORT=prepare.ROOT/'reports/b1_remaining_kaggle_20261025/paired_evaluation001/export_cpu001/revision004'

class Boundary(BaseException):pass

def mapped(source,home):
    class Mapping(ast.NodeTransformer):
        def visit_Constant(self,node):
            if isinstance(node.value,str) and node.value.startswith('/kaggle/'):
                return ast.copy_location(ast.Constant(str(home/node.value.removeprefix('/kaggle/'))),node)
            return node
    return compile(ast.fix_missing_locations(Mapping().visit(ast.parse(source))),'sandbox-mapped-exact-source','exec')

def outer(home):
    (home/'working').mkdir(parents=True)
    calls=[]
    def launch(argv,**kwargs):
        worker=Path(argv[-1]);assert worker.is_file()
        assert worker.read_bytes()==(prepare.HERE/'worker.py').read_bytes()
        assert kwargs['start_new_session'] is True and kwargs['env']['CUDA_VISIBLE_DEVICES']==''
        calls.append({'argv':list(map(str,argv)),'worker_sha256':prepare.sha(worker)})
        raise Boundary()
    notebook=json.loads((prepare.HERE/'notebook.ipynb').read_bytes())
    with patch.object(subprocess,'Popen',side_effect=launch):
        try:exec(mapped(''.join(notebook['cells'][0]['source']),home),{})
        except Boundary:pass
    assert len(calls)==1
    return calls

def mount(home,environment_manifest=None):
    inputs=home/'input';inputs.mkdir()
    def link(source,target):
        target.parent.mkdir(parents=True,exist_ok=True);os.link(source,target)
    packet=prepare.ROOT/'.runtime/b1_exposure_screen_20261025/qualification_packet001'
    for name in ('BINDING.json','source.bin','training.bin','state.bin'):link(packet/name,inputs/'b1'/name)
    cpu=prepare.ROOT/'.runtime/act_eval_suffix_kaggle_20261026/provider_cpu001/layout_revision001/readback'
    proof=json.loads(prepare.READBACK.read_bytes())
    for name,ref in proof['files'].items():
        assert (cpu/name).stat().st_size==ref['bytes'] and prepare.sha(cpu/name)==ref['sha256']
        link(cpu/name,inputs/'cpu'/name)
    final=prepare.ROOT/'.runtime/b1_remaining_kaggle_20261025/paired_evaluation001/cpu_dispatch001/packet'
    for name in ('state.pt','B1_PREDECESSOR_ACCEPTANCE.json'):link(final/name,inputs/'final'/name)
    if environment_manifest:
        assert prepare.sha(environment_manifest)=='008c68fb8cbf2ba08c103d5770bafb1138259768b409dcbe286d4e78fa192c0c'
        link(environment_manifest,inputs/'environment/manifest.json')

def worker(home):
    """Real source/CPU checks and interpreter preparation; stub only heavy stages."""
    if sys.platform!='linux':raise ValueError('Use existing Linux for actual exact interpreter preparation')
    events=[];real_run=subprocess.run
    def command(argv,**kwargs):
        if len(argv)>3 and argv[2]=='-c' and 'from research.kaggle_adapter_20261024.environment import prepare' in argv[3]:
            # Full 4.5GB joint restore is deliberately not installed in this test.
            assert Path(argv[4],'manifest.json').is_file()
            Path(argv[-1]).write_text(str(sys.executable))
            events.append('joint_environment_restore_stubbed');return subprocess.CompletedProcess(argv,0)
        if len(argv)>3 and argv[2]=='-c' and argv[3].startswith('from research.pusht_formal_act_20261024.portable_unit.manifest import stage'):
            assert Path(argv[4]).is_file();Path(argv[5]).mkdir()
            events.append('dataset_extract_stubbed');return subprocess.CompletedProcess(argv,0)
        if len(argv)>3 and argv[2]=='-c' and argv[3].startswith('import bridge,json,sys;'):
            assert Path(argv[-1]).is_file() and Path(argv[-2]).is_file()
            prep=prepare.validate()
            assert prepare.sha(argv[-1])==prep['final_input']['state_sha256']
            assert prepare.sha(argv[-2])==prep['final_input']['receipt_sha256']
            # Import bridge only: declarations and original source validation, no child call.
            import importlib.util
            path=Path(kwargs['cwd'])/'bridge.py'
            spec=importlib.util.spec_from_file_location('sandbox_bridge',path)
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            module.validate_final(module.read(argv[-2]),module.read(argv[-3]))
            events.append('scientific_child_boundary_blocked');raise Boundary()
        events.append('original_exact_interpreter_subprocess')
        return real_run(argv,**kwargs)
    class NoScience:
        def find_spec(self,fullname,*args):
            if fullname.split('.')[0] in ('torch','mujoco','gymnasium','lerobot'):
                raise AssertionError('Scientific import forbidden in sandbox: '+fullname)
    guard=NoScience();sys.meta_path.insert(0,guard)
    try:
        with patch.object(subprocess,'run',side_effect=command):
            try:exec(mapped(prepare.worker_source(),home),{})
            except Boundary:pass
    finally:sys.meta_path.remove(guard)
    assert events[-1]=='scientific_child_boundary_blocked'
    return events

def main():
    prepare.validate();home=REPORT/('sandbox-'+uuid.uuid4().hex);home.mkdir(parents=True)
    outer_result=outer(home)
    manifest=Path(sys.argv[1]) if len(sys.argv)>1 else None
    mount(home,manifest)
    events=worker(home)
    result={'status':'SANDBOX_BOOTSTRAP_TO_SCIENCE_BOUNDARY_PASS','home':str(home),
        'outer_worker_launch_intercept':outer_result,'worker_events':events,'real_exact_runtime_prepare':True,
        'joint_environment_install':False,'dataset_extract':False,'model_calls':0,'updates':0,'native_calls':0,'provider_calls':0}
    (home/'RESULT.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))

if __name__=='__main__':main()
