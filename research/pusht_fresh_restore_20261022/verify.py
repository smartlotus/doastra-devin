"""Real clean input initialization and targeted archive/VM-identity counterexamples."""
from pathlib import Path
from hashlib import sha256
from io import BytesIO
import importlib.util
import json
import shutil
import tarfile
import tempfile

from .cloud import extract_parent, install_runtime_driver, require_new_vm

ROOT=Path(__file__).resolve().parents[2]


def run(output):
    actual=ROOT/'reports/pusht_min_train_20261021/attempt004/archive_metadata/A_RESULT.json'
    raw=actual.read_bytes();parent=json.loads(raw)
    original=(ROOT/'research/pusht_min_train_20261021/driver_runtime_r3.py').read_text()
    source=ROOT/'research/pusht_fresh_restore_20261022/driver.py';fresh=source.read_text()
    guard="        parent_boot=os.environ.get('PUSHT_PARENT_BOOT_ID')\n        current_boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()\n        if not parent_boot or parent_boot==current_boot:raise ValueError('Genuinely new VM boot required')"
    restored=fresh.replace(guard,"        if record['pid']==os.getpid():raise ValueError('New process required')")
    restored=restored.replace("        state.save(run_dir/'replayed_step3.pt',value)\n",'')
    if restored!=original:raise ValueError('Unintended change to original ACT computation')
    checkpoint=b'fixture_checkpoint_not_real_weights'
    ref=dict(reference_result_bytes=len(raw),reference_result_sha256=sha256(raw).hexdigest(),
             checkpoint_bytes=len(checkpoint),checkpoint_identity=parent['identity'],archive=dict(fixture=True))
    results=[]
    scratch=ROOT/'.runtime/pusht_fresh_restore_20261022';scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch,prefix='archive_checks_') as temporary:
        root=Path(temporary)
        for mode in ('positive','missing','duplicate','wrong_result','unsafe'):
            archive=root/(mode+'.tar');directory=root/mode;directory.mkdir()
            entries=[('run/A_RESULT.json',raw),('run/local_step2.pt',checkpoint),('run/B_RESULT.json',b'{}')]
            if mode=='missing':entries=[x for x in entries if x[0]!='run/local_step2.pt']
            if mode=='duplicate':entries.append(('run/local_step2.pt',checkpoint))
            if mode=='wrong_result':entries[0]=('run/A_RESULT.json',raw.replace(b'REFERENCE_COMPLETE',b'REFERENCE_COMPLETX'))
            if mode=='unsafe':entries.append(('../escape',b'bad'))
            with tarfile.open(archive,'w') as tf:
                for name,data in entries:
                    member=tarfile.TarInfo(name);member.size=len(data);tf.addfile(member,BytesIO(data))
            try:
                extract_parent(archive,directory,ref)
                accepted=True
            except ValueError:
                accepted=False
            if accepted!=(mode=='positive'):raise ValueError('Archive gate failed: '+mode)
            if accepted and {p.name for p in directory.iterdir()}!={'A_RESULT.json','local_step2.pt'}:
                raise ValueError('Old B result was imported into fresh execution')
            results.append(mode)
    cfg=dict(endpoint='NEW_OWNED',parent_endpoint='OLD_RELEASED',parent_boot_id='39555280-1c49-474c-baa4-dba8429db9ed')
    require_new_vm(cfg,'00000000-0000-0000-0000-000000000001')
    for same in ('boot','endpoint'):
        altered=dict(cfg)
        if same=='endpoint':altered['endpoint']=altered['parent_endpoint']
        try:require_new_vm(altered,cfg['parent_boot_id'] if same=='boot' else '00000000-0000-0000-0000-000000000001')
        except ValueError:pass
        else:raise ValueError('Old VM accepted: '+same)
    # Execute the real new controller boundary: transient GET may retry once;
    # a failed allocation/payload must never be replayed by this helper.
    from . import controller
    from types import SimpleNamespace
    old_process,old_time,old_local=controller.subprocess,controller.time,controller.LOCAL
    with tempfile.TemporaryDirectory(dir=scratch,prefix='read_retry_') as temporary:
        calls=[]
        def run_boundary(*args,**kwargs):
            calls.append(args)
            return SimpleNamespace(returncode=1 if len(calls)==1 else 0,
                    stdout='',stderr='SSLError' if len(calls)==1 else '')
        try:
            controller.LOCAL=Path(temporary)
            controller.subprocess=SimpleNamespace(run=run_boundary)
            controller.time=SimpleNamespace(time_ns=__import__('time').time_ns,sleep=lambda _:None)
            controller.sdk('download','fixture','fixture')
            if len(calls)!=2:raise ValueError('Transient GET retry missing')
            calls.clear()
            try:controller.sdk('allocate')
            except RuntimeError:pass
            else:raise ValueError('Failed allocation incorrectly passed')
            if len(calls)!=1:raise ValueError('Allocation was replayed')
        finally:
            controller.subprocess,controller.time,controller.LOCAL=old_process,old_time,old_local
    # Exercise actual final code and actual existing input/model/config files in
    # a clean root. No model, torch/GPU update, provider request or real weights
    # from the new checkpoint are loaded in these local checks.
    if shutil.disk_usage(scratch).free<8*1024**3+100*1024**2:raise RuntimeError('Insufficient workstation space for bounded clean input check')
    with tempfile.TemporaryDirectory(dir=scratch,prefix='clean_inputs_') as temporary:
        packaged=Path(temporary)
        with tarfile.open(ROOT/'.runtime/pusht_min_train_20261021/bundle_final.tar') as tf:
            for item in tf:
                name=Path(item.name)
                if name.is_absolute() or '..' in name.parts or not item.isfile():raise ValueError('Unsafe input bundle')
                target=packaged/name;target.parent.mkdir(parents=True,exist_ok=True)
                with tf.extractfile(item) as stream,target.open('xb') as out:shutil.copyfileobj(stream,out)
        installed=install_runtime_driver(packaged,dict(driver_source_path=str(source),driver_source_sha256=sha256(source.read_bytes()).hexdigest()))
        spec=importlib.util.spec_from_file_location('actual_fresh_driver_clean',installed)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        proof=module.inputs(packaged)[3]
        previous=json.loads((ROOT/'reports/pusht_min_train_20261021/R3_CLEAN_INITIALIZATION.json').read_text())['actual_inputs']
        if proof!=previous:raise ValueError('Clean actual data/config/first microbatch changed')
    result=dict(status='PASS_FRESH_RESTORE_PRODUCTION_PREPARATION',archive_cases=results,
        same_boot_and_endpoint_refused=True,actual_clean_inputs=proof,
        transient_download_retry_once=True,allocation_not_replayed=True,
        ACT_computation_preserved_except_cross_VM_identity_and_checkpoint_save=True,
        fixture_checkpoint_not_real_weights=True,real_checkpoint_restore='NOT_TESTED',GPU_calls=0,VM_requests=0)
    Path(output).write_text(json.dumps(result,indent=2)+'\n',encoding='utf8');print(json.dumps(result))


if __name__=='__main__':
    import sys
    run(sys.argv[1])
