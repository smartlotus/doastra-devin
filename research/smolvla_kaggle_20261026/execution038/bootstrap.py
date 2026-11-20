"""Controller-side continuation bootstrap; no provider acquisition or credentials.

Call prepare with the original controller's owned Contents client, call(code,label)
and verified upload callback. Then publish its normal interfaces and credential
slot at returned base, construct its RenewalBridge, and call dispatch once.
"""
from pathlib import Path, PurePosixPath
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parents[3]
PACKET_SHA = 'c2acba97bf3e143be0ca1294786020d8c9edf8e029451054de8abcce91343dfb'
PACKET_BYTES = 207247360


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024**2), b''): h.update(block)
    return h.hexdigest()


def launcher_source(original, stage):
    """Keep exact original owner/exit/final envelope, replace only child argv."""
    old = "[sys.executable,'-B',str(base/'remote.py')]"
    if original.count(old) != 1:
        raise ValueError('Original launcher interface changed')
    argv = ("[sys.executable,'-B'," + repr(stage+'/continuation_remote.py') +
            ", '--root',str(base),'--packet-code'," + repr(stage+'/packet.py') + "]")
    result = original.replace(old, argv)
    compile(result, 'continuation_launcher.py', 'exec')
    return result


def resource_code():
    # Before uploading the 207MB packet or fetching the 1GB source/environment.
    return '''import sys, subprocess, shutil
assert sys.platform == 'linux', 'Original Linux runtime required'
assert sys.version.split()[0] == '3.13.15', 'Exact original Python3.13.15 required'
names = subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'], text=True).splitlines()
assert len(names) == 1 and 'L4' in names[0], 'Original single L4 required; no T4 substitution'
assert shutil.disk_usage('/content').free >= 40*1024**3, 'Original 40GiB worker admission floor'
'''


def unpack_code(stage, base):
    return ('import runpy, os\nfrom pathlib import Path\n'
            'p=runpy.run_path('+repr(stage+'/packet.py')+')\n'
            'p["unpack"]('+repr(stage+'/continuation001.tar')+','+repr(base)+','+repr(PACKET_SHA)+')\n'
            'b=Path('+repr(base)+')\n'
            '(b/".private").mkdir(mode=0o700)\nos.chmod(b/".private",0o700)\n'
            'e=runpy.run_path(str(b/"resume_entry.py"))\n'
            'r=e["preflight"](b,runtime=False)\n'
            'assert r["pass"] and r["missing_input_count"]==79, r\n')


def prepare(*, operation, private, call, upload, packet=None):
    """upload(local, absolute_remote) must provide full-byte readback verification.

    private is a fresh scoped local staging directory. The intent file is created
    before any remote side effect and blocks retries after ambiguous outcomes.
    Existing host controller still owns acquisition, renewal, STOP and release.
    """
    if not re.fullmatch(r'[a-z][a-z0-9_]{5,63}', operation):
        raise ValueError('Explicit unique operation name required')
    private = Path(private)
    if not private.is_dir(): raise ValueError('Existing owner-private directory required')
    packet = Path(packet) if packet else ROOT/'reports/smolvla_kaggle_20261026/continuation001.tar'
    if packet.stat().st_size != PACKET_BYTES or sha(packet) != PACKET_SHA:
        raise ValueError('Exact original continuation packet required')
    stage = '/content/'+operation+'_bootstrap'
    base = '/content/'+operation
    files = {
        'packet.py': ROOT/'research/smolvla_kaggle_20261026/packet.py',
        'continuation_remote.py': ROOT/'research/smolvla_kaggle_20261026/resume_20261028/continuation_remote.py',
        'restore_original_inputs.py': ROOT/'research/smolvla_kaggle_20261026/resume_20261028/restore_original_inputs.py',
    }
    original = ROOT/'reports/smolvla_base250_20261023_readback_fix/remote_launcher.py'
    launcher = private/'continuation_launcher.py'
    rendered = launcher_source(original.read_text('utf-8'), stage)
    with (private/'BOOTSTRAP_INTENT038.json').open('x') as out:
        json.dump(dict(base=base,stage=stage,packet_sha256=PACKET_SHA,
                       original_launcher_sha256=sha(original),
                       sources={name:sha(path) for name,path in files.items()},replay=False),out)
    call(resource_code(), 'CONTINUATION_L4_ADMISSION')
    with launcher.open('x',encoding='utf-8',newline='\n') as out: out.write(rendered)
    call('from pathlib import Path\nassert not Path('+repr(base)+').exists()\nPath('+repr(stage)+').mkdir()', 'CONTINUATION_STAGE_CREATE')
    files['continuation_launcher.py'] = launcher
    files['continuation001.tar'] = packet
    receipts = {}
    for name,path in files.items():
        receipts[name] = upload(path,stage+'/'+name)
        receipt = receipts[name]
        if (receipt.get('status') != 'READBACK_VERIFIED' or receipt.get('sha256') != sha(path)
                or receipt.get('bytes') != path.stat().st_size):
            raise ValueError('Unverified bootstrap transfer: '+name)
    call(unpack_code(stage,base), 'CONTINUATION_UNPACK')
    result = dict(base=base,stage=stage,launcher=stage+'/continuation_launcher.py',receipts=receipts,
                  scientific_worker_started=False,requires_current_controller_interfaces=True)
    with (private/'BOOTSTRAP_READY038.json').open('x') as out: json.dump(result,out)
    return result


def dispatch(prepared, *, private, call):
    """Call ONLY after original controller credential confirmation and bridge setup.

    On any call error retain intent and let original observer reconcile same base;
    never call dispatch again. This does not replace host observation or release.
    """
    base, launcher = prepared['base'], prepared['launcher']
    if str(PurePosixPath(launcher).parent) != prepared['stage']:
        raise ValueError('Launcher stage differs')
    with (Path(private)/'COMPUTE_DISPATCH_INTENT038.json').open('x') as out:
        json.dump(dict(base=base,launcher=launcher,replay=False),out)
    code = ('from pathlib import Path\nimport subprocess,sys,json\nb=Path('+repr(base)+')\n'
            'for n in ("LEASE.json","HOST_CONTEXT.json","RENEWAL_CONFIG.json","COST_GUARD.json","SYNC_STATUS.json",".private/access.json","PUBLICATION_SLOT.json"):\n'
            ' assert (b/n).is_file(), n\n'
            'assert not (b/"STOP").exists() and not (b/"HOST_OWNER.json").exists()\n'
            'log=(b/"launcher_stdout.log").open("xb")\n'
            'p=subprocess.Popen([sys.executable,"-B",'+repr(launcher)+',str(b)],cwd=b,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)\nprint(p.pid)')
    call(code,'CONTINUATION_DISPATCH')
