"""Build an explicit small engineering source overlay; no provider mutation.

Original dataset/source/config bytes remain unchanged. The copied worker only
accepts its exact hash-bound working CONFIG, whose one path uses the observed
provider alias. All original restore/library/source checks remain in place.
"""
import base64
import hashlib
import json
from pathlib import Path
from .alias_readback import ORIGINAL, REMOTE

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
REPORT=ROOT/'reports/can_kaggle_20261026/continuation014'
SOURCE=ROOT/'.runtime/can_kaggle_20261026/runtime012_stage/input'
MOUNT='/kaggle/input/datasets/lotus30/can-cpu-restore-assets012'
WORK='/kaggle/working/can_cpu012_engineering014_bundle'


def digest(data): return hashlib.sha256(data).hexdigest()
def encoded(value): return (json.dumps(value,indent=2)+'\n').encode()


def revised_config(original):
    value=json.loads(json.dumps(original))
    key='/usr/lib/x86_64-linux-gnu/'+ORIGINAL
    if value['external_library_paths'].get(key)!=MOUNT+'/'+ORIGINAL:
        raise ValueError('Original exact mounted library path required')
    if MOUNT+'/'+REMOTE in value['external_library_paths'].values():
        raise ValueError('Alias collision')
    value['external_library_paths'][key]=MOUNT+'/'+REMOTE
    return value


def main():
    dest=HERE/'alias_stage'
    dest.mkdir(exist_ok=False)
    original_manifest=json.loads((SOURCE/'SOURCE_SHA256.json').read_text())
    original_config=(SOURCE/'CONFIG.json').read_bytes()
    if digest(original_config)!='38c6a767def38d6e37cab20ba942ab54978e2a5ef85d438c3c36059cbb7f5113':
        raise ValueError('Original configuration changed')
    config=encoded(revised_config(json.loads(original_config)))
    config_sha=digest(config)
    files={}
    changes=[]
    for row in original_manifest['files']:
        original=(SOURCE/row['path']).read_bytes()
        if len(original)!=row['bytes'] or digest(original)!=row['sha256']:
            raise ValueError('Original staged source changed')
        data=original
        if row['path']=='worker.py':
            text=original.decode()
            needle="    path=Path(path).resolve()\n    if not path.is_relative_to('/kaggle/input')"
            # Work on decoded line endings but preserve all untouched source
            # bytes; the staged worker uses CRLF on this host.
            newline='\r\n' if '\r\n' in text else '\n'
            normalized=text.replace('\r\n','\n')
            replacement=("    path=Path(path).resolve()\n"
                "    if path == BUNDLE/'CONFIG.json':\n"
                "        if sha(path) != "+repr(config_sha)+": raise ValueError('Explicit alias configuration differs')\n"
                "        return path\n"
                "    if not path.is_relative_to('/kaggle/input')")
            if normalized.count(needle)!=1: raise ValueError('Exact mounted guard context changed')
            data=normalized.replace(needle,replacement).replace('\n',newline).encode()
            changes.append(dict(file=row['path'],original_sha256=row['sha256'],revised_sha256=digest(data),
                change='Accept only exact local CONFIG path and SHA; all data mounts retain original restriction'))
        files[row['path']]=data
    manifest=dict(files=[dict(path=name,bytes=len(data),sha256=digest(data)) for name,data in files.items()])
    files['SOURCE_SHA256.json']=encoded(manifest)
    files['CONFIG.json']=config
    supervisor=(HERE/'supervise.py').read_text()
    original_wrapper_sha=digest(supervisor.encode())
    supervisor=supervisor.replace("SOURCE_SHA = '7aaad4ef6781f9ec8ca6e960d34cad455d69e38afbdfc93ff73cc0d6d4dbc80f'",'SOURCE_SHA = '+repr(digest(files['SOURCE_SHA256.json'])))
    supervisor=supervisor.replace("CONFIG_SHA = '38c6a767def38d6e37cab20ba942ab54978e2a5ef85d438c3c36059cbb7f5113'",'CONFIG_SHA = '+repr(config_sha))
    old="    if not bundle.is_relative_to('/kaggle/input') or not config.is_relative_to(bundle):"
    new='    if bundle != Path('+repr(WORK)+") or config != bundle/'CONFIG.json':"
    if supervisor.count(old)!=1: raise ValueError('Exact supervisor mount guard changed')
    supervisor=supervisor.replace(old,new)
    files['supervise_alias.py']=supervisor.encode()
    for name,data in files.items(): (dest/name).write_bytes(data)
    frozen={name:dict(bytes=len(data),sha256=digest(data)) for name,data in files.items()}
    code=('from pathlib import Path\nimport base64,hashlib,json,subprocess,sys\n'
        'mount=Path('+repr(MOUNT)+')\n'
        "if hashlib.sha256((mount/'SOURCE_SHA256.json').read_bytes()).hexdigest()!='7aaad4ef6781f9ec8ca6e960d34cad455d69e38afbdfc93ff73cc0d6d4dbc80f': raise ValueError('Original source manifest changed')\n"
        "if hashlib.sha256((mount/'CONFIG.json').read_bytes()).hexdigest()!='38c6a767def38d6e37cab20ba942ab54978e2a5ef85d438c3c36059cbb7f5113': raise ValueError('Original config changed')\n"
        "for row in json.loads((mount/'SOURCE_SHA256.json').read_text())['files']:\n"
        "    data=(mount/row['path']).read_bytes()\n"
        "    if len(data)!=row['bytes'] or hashlib.sha256(data).hexdigest()!=row['sha256']: raise ValueError('Original source bytes changed')\n"
        'files='+repr({name:base64.b64encode(data).decode() for name,data in files.items()})+'\n'
        'frozen='+repr(frozen)+'\n'
        'bundle=Path('+repr(WORK)+');bundle.mkdir(exist_ok=False)\n'
        'for name,value in files.items():\n'
        '    data=base64.b64decode(value)\n'
        "    if len(data)!=frozen[name]['bytes'] or hashlib.sha256(data).hexdigest()!=frozen[name]['sha256']: raise ValueError('Engineering source changed')\n"
        "    with (bundle/name).open('xb') as stream: stream.write(data)\n"
        "result=subprocess.run([sys.executable,'-B',str(bundle/'supervise_alias.py'),'--bundle',str(bundle),'--config',str(bundle/'CONFIG.json'),'--wrapper-sha256',frozen['supervise_alias.py']['sha256']])\n"
        "if result.returncode: raise RuntimeError('CPU restore/finalization failed; retain all outputs')\n")
    compile(code,'alias014_notebook','exec')
    notebook=json.loads((REPORT/'notebook014.ipynb').read_text())
    notebook['cells'][1]['source']=code.splitlines(keepends=True)
    binding=dict(status='EXPLICIT_ALIAS_ENGINEERING_STAGE_NOT_VM_VERIFIED',aliases={ORIGINAL:REMOTE},
        dataset_ref='lotus30/can-cpu-restore-assets012/1',original_wrapper_sha256=original_wrapper_sha,
        original_config_sha256=digest(original_config),revised_config_sha256=config_sha,
        files=frozen,source_changes=changes,provider_calls=0,vm_submitted=False,
        notebook_code_sha256=digest(code.encode()),remote_stop_transport=False,
        provider_seconds=2400,science_calls=0)
    for name,value in [('notebook014_alias.ipynb',notebook),('ALIAS_STAGE_BINDING.json',binding)]:
        with (REPORT/name).open('x') as stream: json.dump(value,stream,indent=2);stream.write('\n')
    print(json.dumps(dict(status=binding['status'],files=len(files),config_sha256=config_sha)))


if __name__=='__main__': main()
