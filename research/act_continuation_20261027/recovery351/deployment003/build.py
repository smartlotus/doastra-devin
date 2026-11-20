"""Local real-byte package builder; no provider, credentials or model construction."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import tarfile
from research.pusht_formal_eval_20261024.ledger import read,digest,file_sha,durable_new
from ..evidence import Evidence, reference
from .binding import TASK,require

ROOT=Path(__file__).resolve().parents[4]
REPORT=ROOT/'reports/act_continuation_20261027/recovery351/deployment003'
RUNTIME=ROOT/'.runtime/act_continuation_20261027/recovery351/deployment003'
OLD=ROOT/'reports/act_eval_suffix_kaggle_20261026/prospective_mainline004_prefix_order/prepared005'
PACKET_SHA='accdd7c11a31c60d8deb9faba18e3be002da1599cd7547e88f7ab5912fc2cb6f'
INHERITANCE=ROOT/'reports/act_continuation_20261027/recovery351/INHERITANCE002.json'
CLOSURE=ROOT/'reports/act_continuation_20261027/closure_review001/ROOT_ACCEPTANCE.json'
PREFIX='research/act_continuation_20261027/recovery351/deployment003/'


def raw(value):return value if isinstance(value,bytes) else value.read_bytes()
def sha(value):return hashlib.sha256(raw(value)).hexdigest()
def row(name,value):return dict(path=name,bytes=len(value) if isinstance(value,bytes) else value.stat().st_size,sha256=sha(value))


def inventory():
    packet=OLD/'input/SOURCE_PACKET.tar.bin'
    require(file_sha(packet)==PACKET_SHA,'Original004 packet identity')
    evidence=Evidence(ROOT,reference(ROOT,INHERITANCE))
    files={}
    with tarfile.open(packet) as archive:
        for member in archive:
            require(member.isfile() and not Path(member.name).is_absolute() and '..' not in Path(member.name).parts,
                    'Original packet regular relative inventory')
            files[member.name]=archive.extractfile(member).read()
    original=read(OLD/'PAYLOAD_DRAFT.json')
    config=json.loads(raw(files['CONFIG.json'])); bootstrap=json.loads(raw(files['BOOTSTRAP_PLAN.json']))
    model_proofs={key:json.loads(raw(files[value['model_provider_ref']['path']])) for key,value in bootstrap['model_inputs'].items()}
    # Recovered acceptance deliberately keeps the same root-relative originals.
    for ref in evidence.value['assets']:
        path=ROOT/ref['path']
        if ref['path'] in files:require(sha(files[ref['path']])==ref['sha256'],'Conflicting original package/evidence')
        files[ref['path']]=path
    for path in (INHERITANCE,CLOSURE,CLOSURE.with_name('EVIDENCE.json'),CLOSURE.with_name('REPORT.md')):
        if path.exists():files[path.relative_to(ROOT).as_posix()]=path
    for name in ('audit.py','integration.py','recovery_readonly.py','recovered_audit.py'):
        path=ROOT/'research/act_continuation_20261027'/name;files[path.relative_to(ROOT).as_posix()]=path
    for directory in (ROOT/'research/act_continuation_20261027/recovery351',
                      ROOT/'research/act_continuation_20261027/recovery351/worker002',Path(__file__).parent):
        for path in directory.glob('*.py'):
            if path.name.startswith('test_') or path.name=='linux_smoke.py':continue
            files[path.relative_to(ROOT).as_posix()]=path
    original_modules=[
      'research/act_eval_suffix_kaggle_20261026/prospective_mainline004_prefix_order/'+n
      for n in ('host_runtime.py','expanded_restore.py','read_retry.py')]
    original_modules += ['research/act_eval_suffix_kaggle_20261026/prospective_mainline001/'+n
                         for n in ('owned.py','relay.py')]
    original_modules += ['research/act_time_mix_20261021/formal_v1/cloud_entry.py']
    # The admission adapter checks these exact runtime dependencies.  Keep
    # their current bytes in the packet even when the historical packet only
    # carried a copied subset; this makes the late-bound source closure
    # independently verifiable from the deployed root.
    required_runtime = [
      'research/act_eval_suffix_20261024/evaluate.py',
      'research/act_eval_suffix_20261024/worker.py',
      'research/pusht_formal_eval_20261024/ledger.py',
      'research/pusht_formal_eval_20261024/design.py',
      'research/pusht_formal_eval_20261024/persistence.py',
      'research/pusht_formal_eval_20261024/qualify.py',
      'research/act_time_20261021/serving.py',
      'research/act_time_20261021/formal_native.py',
    ]
    original_modules += required_runtime
    for name in original_modules:files[name]=ROOT/name
    files['ORIGINAL_EXACT_BOOTSTRAP002.py']=OLD/'input/bootstrap.py'
    provenance=read(ROOT/'reports/act_eval_suffix_kaggle_20261026/prospective_mainline003_diagnostics/LOCAL_ENVIRONMENT_ARCHIVE.json')
    # No checkpoint bytes copied. Exact existing provider refs remain in original packet.
    require(not any(name.endswith('.pt') for name in files),'Checkpoint must remain provider-only')
    source=[row(name,value) for name,value in sorted(files.items()) if name.endswith('.py')]
    budgets=dict(setup_seconds=1800,worker_seconds=36000,closeout_reserve_seconds=1800,
        stop_grace_seconds=180,provider_seconds=37810,controls=351000,physics_steps=17550000,
        neural_queries=58617,new_qualification_queries=4,native_fixture_seconds=180,
        qualification_controls=49,qualification_physics=2450,qualification_renders=6)
    # Preserve every original bootstrap payload field, then let cold_boot
    # override only the fields that must be late-bound (config, mounts,
    # grant, and fresh home).  Dropping fields such as overlay/scope_raw or
    # bootstrap_sha256 silently changes the original child contract.
    payload_keys=tuple(k for k in original if k not in
                       {'config','home','grant_ref','grant','runtime_mount',
                        'training_mount'})
    plan=dict(schema='ACT_RECOVERY351_DEPLOYMENT003',task_id=TASK,
        authority='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016',assignments=1,replacements=0,
        budgets=budgets,inheritance=reference(ROOT,INHERITANCE),closure=reference(ROOT,CLOSURE),source=source,
        original_host_runtime=next(r for r in source if r['path'].endswith('prospective_mainline004_prefix_order/host_runtime.py')),
        original_relay=next(r for r in source if r['path'].endswith('prospective_mainline001/relay.py')),
        original_exact_bootstrap=next(r for r in source if r['path']=='ORIGINAL_EXACT_BOOTSTRAP002.py'),
        exact_runtime_payload={k:original[k] for k in payload_keys},training_archive_provenance=provenance,
        original_packet_sha256=PACKET_SHA,model_provider_refs=model_proofs,
        actual_assignment=None,actual_boot=None,started_wall=None)
    files['DEPLOYMENT003.json']=(json.dumps(plan,sort_keys=True,indent=2)+'\n').encode()
    return files,plan


def prepare(destination):
    """Call only after Root releases any disk/source-freeze hold. No overwrite."""
    files,plan=inventory();destination=Path(destination).resolve();destination.relative_to(RUNTIME)
    destination.mkdir(parents=True,exist_ok=False)
    packet=destination/'RECOVERY351_PACKET.tar'
    # Single archive, no second checkpoint/tree copy. Streams original verified files.
    with packet.open('xb') as stream:
        with tarfile.open(fileobj=stream,mode='w',format=tarfile.PAX_FORMAT) as archive:
            import io
            for name,value in sorted(files.items()):
                info=tarfile.TarInfo(name);info.size=len(value) if isinstance(value,bytes) else value.stat().st_size
                info.mtime=0;info.mode=0o600
                if isinstance(value,bytes):archive.addfile(info,io.BytesIO(value))
                else:
                    with value.open('rb') as data:archive.addfile(info,data)
    with tarfile.open(packet) as archive:
        require(len(archive.getmembers())==len(files),'Exact generated packet inventory')
        for member in archive:
            require(hashlib.sha256(archive.extractfile(member).read()).hexdigest()==sha(files[member.name]),
                    'Actual generated member SHA')
    boot=Path(__file__).with_name('cold_boot.py')
    (destination/'cold_boot.py').write_bytes(boot.read_bytes())
    index=dict(status='LOCAL_PACKAGE_READY_NO_ASSIGNMENT_NO_PROVIDER_CALLS',packet=reference(ROOT,packet),
        boot=reference(ROOT,destination/'cold_boot.py'),files=[row(n,v) for n,v in sorted(files.items())],
        plan=plan,model_bytes_included=0,model_bytes_to_restore=sum(p['bytes'] for p in plan['model_provider_refs'].values()),
        actual_assignment_bound=False)
    durable_new(destination/'PACKAGE.json',index)
    code='''import os, subprocess, sys, hashlib
from pathlib import Path
packet=Path(os.environ['ACT_RECOVERY351_PACKET'])
boot=packet.with_name('cold_boot.py')
assert hashlib.sha256(boot.read_bytes()).hexdigest()==BOOT_SHA
subprocess.run([sys.executable,str(boot),'--packet',str(packet),'--packet-sha256',PACKET_SHA,
 '--assignment',os.environ['ACT_RECOVERY351_ACTUAL_ASSIGNMENT'],
 '--grant',os.environ['ACT_RECOVERY351_SHORT_GRANT'],
 '--runtime-mount',os.environ['ACT_RECOVERY351_RUNTIME_MOUNT'],
 '--training-mount',os.environ['ACT_RECOVERY351_TRAINING_MOUNT'],
 '--home',os.environ['ACT_RECOVERY351_FRESH_HOME'],
 '--output',os.environ['ACT_RECOVERY351_OUTPUT']],check=True)
'''.replace('BOOT_SHA',repr(file_sha(boot))).replace('PACKET_SHA',repr(file_sha(packet)))
    compile(code,'recovery351_actual_assignment_entry','exec')
    notebook=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')),
        cells=[dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=code.splitlines(keepends=True))])
    durable_new(destination/'notebook.ipynb',notebook)
    return {k:index[k] for k in ('status','packet','boot','model_bytes_included','model_bytes_to_restore')}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--destination',type=Path)
    p.add_argument('--inspect-only',action='store_true');a=p.parse_args()
    if a.inspect_only:
        files,plan=inventory()
        print(json.dumps(dict(members=len(files),bytes=sum(row(n,v)['bytes'] for n,v in files.items()),
                             models=plan['model_provider_refs'],budgets=plan['budgets']),indent=2))
    else:
        require(a.destination is not None,'Explicit fresh output required');print(json.dumps(prepare(a.destination)))
