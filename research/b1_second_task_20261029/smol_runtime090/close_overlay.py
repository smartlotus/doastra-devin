"""Recover a four-wheel overlay from verified local bytes; no network or install."""
from pathlib import Path, PurePosixPath
import ast, base64, csv, email, hashlib, io, json, os, shutil, subprocess, sys, tarfile, zipfile
import importlib.metadata as metadata
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'reports/b1_second_task_20261029/smol_runtime090'
RT=ROOT/'.runtime/smol_runtime090'
FLOOR=3*1024**3

def sha(b): return hashlib.sha256(b).hexdigest()
def write(n,v): (OUT/n).write_text(json.dumps(v,indent=2)+'\n',encoding='utf-8')
def reserve():
    free=shutil.disk_usage(ROOT).free
    assert free >= FLOOR+32*1024**2, free
    return free

def main():
    free_before=reserve()
    contract_path=ROOT/'reports/b1_second_task_20261029/smol_runtime085/CONTRACT.json'
    contract=json.loads(contract_path.read_text())
    old=json.loads((ROOT/'reports/b1_second_task_20261029/smol_runtime088/ACQUISITION.json').read_text())
    expected=contract['overlay']+contract['full_smol_extras_additional']+contract['full_smol_extras_blocker']['candidates']
    originals=old['artifacts']
    for x,e in zip(originals,expected):
        assert all(x[k]==e[k] for k in ('filename','bytes','sha256','url'))
        raw=(ROOT/x['path']).read_bytes()
        assert len(raw)==e['bytes'] and sha(raw)==e['sha256']
    write('ACQUISITION.json',dict(mode='all_existing_artifacts_reverified_read_only',download_bytes=0,network_seconds=0,get_attempts=0,artifacts=originals,free_before=free_before))
    archive=ROOT/originals[-1]['path']
    source=RT/'source'; source.mkdir(exist_ok=True)
    with tarfile.open(archive) as t:
        members=[]
        for m in t.getmembers():
            p=PurePosixPath(m.name)
            assert not p.is_absolute() and '..' not in p.parts and '\\' not in m.name
            assert m.isfile() or m.isdir()
            dest=source/m.name
            assert dest.resolve().is_relative_to(source.resolve())
            if m.isdir(): dest.mkdir(parents=True,exist_ok=True)
            else:
                dest.parent.mkdir(parents=True,exist_ok=True)
                raw=t.extractfile(m).read(); assert len(raw)==m.size; dest.write_bytes(raw)
            members.append(dict(name=m.name,bytes=m.size))
    cwd=source/'docopt-0.6.2'
    setup=(cwd/'setup.py').read_text()
    assert sha(setup.encode())=='0196d5c4667cbe5bf46343b944c59c81fbefe595dd1ad8644aa7fbc7466a2efc'
    doc=(cwd/'docopt.py').read_text()
    ast.parse(setup); ast.parse(doc)
    imports=[ast.unparse(n) for n in ast.walk(ast.parse(doc)) if isinstance(n,(ast.Import,ast.ImportFrom))]
    write('ARCHIVE_REVIEW.json',dict(members=members,setup_py=setup,setup_cfg=(cwd/'setup.cfg').read_text(),docopt_imports=imports,review='setup imports setuptools and docopt version, reads local README and declares one pure Python module. docopt imports only sys/re. No external commands, extensions or dependency installation declared.',source_sha256=originals[-1]['sha256']))
    wheels=RT/'wheels'; wheels.mkdir(exist_ok=True)
    temp=RT/'tmp'; temp.mkdir(exist_ok=True)
    guard='''import sys, socket, runpy, platform
# Load trusted installed build tools before denying child processes; platform uses cmd ver on Windows.
import setuptools, wheel.bdist_wheel
platform.uname()
blocked=[]
def audit(event,args):
    if event in ('socket.__new__','socket.connect','socket.getaddrinfo','subprocess.Popen','os.system','os.exec','os.posix_spawn'):
        raise RuntimeError('offline build denied '+event)
sys.addaudithook(audit)
try:
    socket.socket()
except RuntimeError:
    pass
else:
    raise AssertionError('network guard ineffective')
sys.argv=['setup.py','bdist_wheel','--universal','--dist-dir',sys.argv[1]]
runpy.run_path('setup.py',run_name='__main__')
'''
    cmd=[sys.executable,'-B','-c',guard,str(wheels)]
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PIP_NO_INDEX='1',TMP=str(temp),TEMP=str(temp))
    reserve()
    r=subprocess.run(cmd,cwd=cwd,env=env,text=True,capture_output=True,timeout=60)
    write('BUILD.json',dict(command=cmd,cwd=str(cwd.relative_to(ROOT)),returncode=r.returncode,stdout=r.stdout,stderr=r.stderr,python=sys.version,tools={n:metadata.version(n) for n in ('setuptools','wheel')},network='Python audit hook rejects socket creation/connect/DNS and external processes; guard socket creation tested before setup',install=False))
    assert r.returncode==0
    wheel=wheels/'docopt-0.6.2-py2.py3-none-any.whl'
    rows=[]
    for x in originals[:3]:
        reserve(); dst=wheels/x['filename']; shutil.copyfile(ROOT/x['path'],dst)
        rows.append(dict(x,path=str(dst.relative_to(ROOT)).replace('\\','/'),mode='reused_verified_copy',source_path=x['path']))
    rows.append(dict(name='docopt',version='0.6.2',filename=wheel.name,path=str(wheel.relative_to(ROOT)).replace('\\','/'),bytes=wheel.stat().st_size,sha256=sha(wheel.read_bytes()),source_sha256=originals[-1]['sha256'],mode='built_offline'))
    validation=[]
    for x in rows:
        raw=(ROOT/x['path']).read_bytes(); assert len(raw)==x['bytes'] and sha(raw)==x['sha256']
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            assert z.testzip() is None
            names=z.namelist(); assert len(names)==len(set(names))
            assert all(not PurePosixPath(n).is_absolute() and '..' not in PurePosixPath(n).parts and '\\' not in n for n in names)
            mn=[n for n in names if n.endswith('.dist-info/METADATA')]; assert len(mn)==1
            msg=email.message_from_bytes(z.read(mn[0])); assert msg['Name'].lower()==x['name'] and msg['Version']==x['version']
            rec=[n for n in names if n.endswith('.dist-info/RECORD')]; assert len(rec)==1
            seen=set()
            for n,h,s in csv.reader(io.StringIO(z.read(rec[0]).decode())):
                assert n in names and n not in seen; seen.add(n)
                if n==rec[0]: assert not h and not s; continue
                b=z.read(n); assert int(s)==len(b)
                alg,digest=h.split('=',1); assert alg=='sha256'
                assert base64.urlsafe_b64encode(hashlib.sha256(b).digest()).rstrip(b'=').decode()==digest
            assert seen=={n for n in names if not n.endswith('/')}
            py=[n for n in names if n.endswith('.py')]
            for n in py: compile(z.read(n),n,'exec',dont_inherit=True)
            validation.append(dict(name=x['name'],record_entries=len(seen),syntax_files=len(py),requires_dist=msg.get_all('Requires-Dist',[]),wheel=z.read(mn[0].replace('METADATA','WHEEL')).decode(),passed=True))
    # Exercise pure Python payloads in memory without installation or model/native imports.
    with zipfile.ZipFile(wheel) as z:
        namespace={'__name__':'docopt'}; exec(compile(z.read('docopt.py'),'docopt.py','exec'),namespace)
        parsed=namespace['docopt']('Usage: demo [--flag] <name>',argv=['--flag','alice'])
        assert parsed['--flag'] is True and parsed['<name>']=='alice'
        assert namespace['__version__']=='0.6.2'
    preserved={x['distribution']:x['cloud_manifest_version'] for x in json.loads((ROOT/'reports/b1_second_task_20261029/smol_runtime_contract083/REPORT.json').read_text())['distribution_comparison'] if x['cloud_present'] and not x['match']}
    assert len(preserved)==8 and preserved['torchvision']=='0.25.0+cu128'
    closure=dict(schema='smol-runtime090-four-artifact-closure-v1',artifacts=rows,contract_sha256=sha(contract_path.read_bytes()),base_manifest_sha256=contract['frozen_environment_manifest_sha256'],preserved_cloud_versions=preserved,scope='Four overlay additions only; restore frozen base separately; not a standalone environment.',model=False,native=False,training=False,provider=False)
    write('ARTIFACTS.json',closure)
    lines=[f"{x['name']}=={x['version']} --hash=sha256:{x['sha256']}" for x in rows]
    (ROOT/'research/b1_second_task_20261029/smol_runtime090/overlay.lock').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write('VERIFICATION.json',dict(status='PASS',wheels=validation,docopt_parse=dict(parsed),no_install=True,no_network=True,free_before=free_before,free_after=shutil.disk_usage(ROOT).free,linux_native_import=False,cloud_runtime=False,model=False,training=False))
    assert shutil.disk_usage(ROOT).free>=FLOOR
    print(json.dumps(dict(status='FOUR_ARTIFACT_CLOSURE_VERIFIED',docopt=rows[-1],preserved=preserved)))
if __name__=='__main__': main()
