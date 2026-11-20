"""Recover original Smol006 bytes locally; no model construction or run replay."""
import hashlib
import json
from pathlib import Path,PurePosixPath
import tarfile
import time

ROOT=Path(__file__).resolve().parents[2]

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    from scripts.colab_maintenance_20261021.storage.mainline_access_v4 import export_mainline,READER_REL,READER_SHA
    from scripts.colab_maintenance_20261021.storage.readonly_drive import create
    from research.pusht_dataset192_export_fix_20261023 import transport_put_v4 as transport
    from research.pusht_dataset192_mainline_recovery_v7_20261023.route import FrozenRoute
    report=ROOT/'reports/smolvla_recovery_20261025';target=ROOT/'.runtime/smolvla_recovery_20261025'
    if report.exists() or target.exists():raise FileExistsError('Existing recovery must be reconciled')
    report.mkdir();target.mkdir();started=time.monotonic()
    try:
        previous=ROOT/'reports/smolvla_partial_resume_20261023'
        audit=json.loads((previous/'RESTORE_AUDIT.json').read_bytes())
        index_path=previous/'metadata_read_001/EVIDENCE_INDEX.json'
        if sha(index_path)!=audit['metadata']['evidence_index']['sha256']:raise ValueError('Index changed')
        index=json.loads(index_path.read_bytes())['files'];names=audit['selected_restore_members']['members']
        terminal=json.loads((ROOT/'reports/smolvla_base250_20261023_readback_fix/RUN006_TERMINAL_AUDIT.json').read_bytes())
        cap=terminal['latest_recovery']
        if cap['sha256']!='a0391c3a07c05fdfabf12c216b5063a5806c288a598c190cb77c4efda03891f1':raise ValueError('Capsule changed')
        matched=[x for x in terminal['checkpoint_provider_refs'] if x['receipt']['sha256']==cap['sha256']]
        if len(matched)!=1 or len(matched[0]['provider_refs'])!=1:raise ValueError('Ambiguous capsule')
        capsule_ref=matched[0]['provider_refs'][0]
        route=FrozenRoute(transport,export_mainline)
        access=route.export(report/'ACCESS_EXPORT.json',minimum=120,cached_only=True)
        if access.get('status')!='MAINLINE_ACCESS_V2_READY':raise ValueError('Cached read access unavailable')
        reader=create(ROOT/READER_REL,READER_SHA,access['access_path'],session=route.session())
        def fetch(ref,path):
            route.check()
            if time.monotonic()-started>1200:raise TimeoutError('Finite readback window')
            with path.open('xb') as output:reader.verify_bytes(ref['file_id'],ref['sha256'],ref['bytes'],output)
            if path.stat().st_size!=ref['bytes'] or sha(path)!=ref['sha256']:raise ValueError('Provider bytes differ')
        archives={};verified={}
        for name in names:
            rel=PurePosixPath(name)
            if rel.is_absolute() or '..' in rel.parts or '\\' in name or ':' in name:raise ValueError('Unsafe selected path')
            ref=index[name];archive=ref['archive'];key=archive['file_id']
            if key not in archives:
                path=target/('archive_'+str(len(archives))+'.tar');fetch(archive,path);archives[key]=path
            with tarfile.open(archives[key]) as tar:
                matches=[m for m in tar if m.name==ref['member']]
                if len(matches)!=1 or not matches[0].isfile():raise ValueError('Missing or ambiguous original member')
                raw=tar.extractfile(matches[0]).read()
            if len(raw)!=ref['bytes'] or hashlib.sha256(raw).hexdigest()!=ref['sha256']:raise ValueError('Original member differs')
            destination=target/'restored'/name;destination.parent.mkdir(parents=True,exist_ok=True);destination.write_bytes(raw)
            verified[name]=ref['sha256']
        capsule=target/'restored/runs/cloud/checkpoints'/cap['file'];fetch(capsule_ref,capsule)
        result={'status':'ORIGINAL_BYTES_RECOVERED_NO_MODEL_RESTORE','members':verified,'archives':len(archives),
            'capsule':dict(path=str(capsule),sha256=sha(capsule),bytes=capsule.stat().st_size),
            'model_constructions':0,'optimizer_updates':0,'native_calls':0,
            'original_run_reopened':False,'fresh_vm_restore_verified':False}
        (report/'READBACK.json').write_text(json.dumps(result,indent=2));print(json.dumps(result['capsule']))
    except BaseException as error:
        (report/'ERROR.json').write_text(json.dumps({'error_type':type(error).__name__,'status':'PRESERVE_PARTIAL_NO_REPLAY'}))
        print(type(error).__name__);raise SystemExit(1)

if __name__=='__main__':main()
