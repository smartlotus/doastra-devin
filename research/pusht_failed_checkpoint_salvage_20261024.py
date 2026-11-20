"""Preserve an exact failed-publication archive locally; no upload or training."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CLOUD = '''
from pathlib import Path
import hashlib,json,os
b=Path(BASE)
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==BOOT
final=json.loads((b/'FINAL.json').read_bytes())
assert final['status']=='FORMAL_EXECUTION_INCOMPLETE'
assert final['all_training_children_closed'] is True
for p in (b/'children').iterdir():
    owner=json.loads((p/'OWNER.json').read_bytes())
    ended=json.loads((p/'EXIT.json').read_bytes())
    assert ended['child']==owner and ended['stdout_closed'] is True
    proc=Path('/proc')/str(owner['pid'])/'stat'
    if proc.exists():
        assert int(proc.read_text().rsplit(')',1)[1].split()[19])!=owner['start_ticks']
source=b/'runs/96_7102/provider/g_002750_c45e3ab768684f9eb5c9cbfb4718691f.COMMITTED.tar'
assert source.stat().st_size==SIZE
dest=b/'failed_checkpoint_salvage001'
dest.mkdir(exist_ok=False)
rows=[];whole=hashlib.sha256()
with source.open('rb') as f:
    while True:
        block=f.read(4*1024**2)
        if not block:break
        name='part_%04d.bin'%len(rows)
        with (dest/name).open('xb') as out:out.write(block)
        whole.update(block)
        rows.append(dict(name=name,bytes=len(block),sha256=hashlib.sha256(block).hexdigest()))
assert whole.hexdigest()==SHA
(dest/'MANIFEST.json').write_text(json.dumps(dict(bytes=SIZE,sha256=SHA,parts=rows)))
print('EXACT_FAILED_ARCHIVE_SPLIT_COMPLETE')
'''


def main():
    from research.pusht_vm_loss_recovery_20261024 import recovery_host as h
    from research.pusht_vm_loss_recovery_20261024.reconnect_host import audit_original
    from scripts.colab_maintenance_20261021.runtime.capture import protect
    from research.pusht_formal_act_20261024.portable_unit.manifest import atomic, read, sha
    report = ROOT/'reports/pusht_vm_loss_recovery_20261024'
    run = report/'gpu001'
    bp = report/'GPU_HOST_BINDING_001.json'
    ticket = ROOT/'webhelp/old/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/drive_transport_20261021/resource_tickets/ACT_VMLOSS_RECOVERY_GPU_20261024_001.json'
    b, _, _ = h.validate(bp, ticket, require_access=False)
    owned, _, _, _ = audit_original(run, bp, ticket, b)
    prior = run/'failure_reconciliation001'
    journal = read(prior/'JOURNAL_IDENTITY.json')
    assert read(prior/'PROVIDER_METADATA_001.json')['http_status'] == 404
    assert owned['notebook_uuid'] == '33732793-06cb-4704-b810-97b544636b38'
    final = read(run/'recovery002/RETURNED/FINAL.json')
    out = run/'salvage001'
    out.mkdir(exist_ok=False)
    private = out/'.private'; private.mkdir(); protect(private)
    sdk = ROOT/'reports/colab_maintenance_20261021/storage/.private/host_reconnect_20261024_sdk001/authorized_user.json'
    from datetime import datetime
    assert datetime.fromisoformat(read(sdk)['expiry'].replace('Z','+00:00')).timestamp()>time.time()+600
    live = h.Live(dict(b, sdk_credential_path=str(sdk), project_root=str(ROOT)))
    live.setup(Path(b['private_dir']), closeout_only=True)
    from colab_cli.client import Assignment, Variant, Accelerator, Shape
    from colab_cli.state import SessionState
    assignment = live.client._get_assignment(uuid.UUID(owned['notebook_uuid']), variant=Variant.GPU, accelerator=Accelerator.T4, shape=Shape(0))
    assert isinstance(assignment, Assignment) and assignment.endpoint==owned['endpoint']
    proxy=assignment.runtime_proxy_info
    session=SessionState(name=b['alias'],endpoint=owned['endpoint'],token=proxy.token,url=proxy.url,token_expires_at=proxy.expires_at(),variant='GPU',accelerator='T4',machine_shape=Shape(0).name)
    client=h.base.original.ReadbackLiveV6.contents(live,session)
    remote=read(run/'REMOTE_BINDING.json')['base']
    from kernel_entry_v3 import open_runtime
    runtime=None
    try:
        runtime=open_runtime(session,private/'kernel')
        code='BASE='+repr(remote)+'\nBOOT='+repr(final['remote_boot_id'])+'\nSIZE='+repr(journal['bytes'])+'\nSHA='+repr(journal['sha256'])+'\n'+CLOUD
        atomic(out/'SPLIT_INTENT.json',dict(endpoint=owned['endpoint'],notebook_uuid=owned['notebook_uuid'],code_sha256=hashlib.sha256(code.encode()).hexdigest(),archive=journal,model_calls=0,provider_writes=0,maximum_dispatches=1))
        outputs=runtime.execute_code(code,timeout=120)
        atomic(private/'OUTPUTS.json',dict(outputs=outputs))
        if any(x.get('output_type')=='error' for x in outputs) or not any('EXACT_FAILED_ARCHIVE_SPLIT_COMPLETE' in x.get('text','') for x in outputs):
            raise RuntimeError('Split outcome unconfirmed; no automatic redispatch')
        client.download(remote+'/failed_checkpoint_salvage001/MANIFEST.json',str(out/'MANIFEST.json'))
        manifest=read(out/'MANIFEST.json')
        assert manifest['sha256']==journal['sha256'] and manifest['bytes']==journal['bytes']
        assert 0<len(manifest['parts'])<=160
        target=ROOT/'.runtime/pusht_failed_checkpoint_salvage_20261024'
        target.mkdir(exist_ok=False)
        archive=target/'step2750.tar.pending'
        with archive.open('xb') as stream:
            for i,part in enumerate(manifest['parts']):
                assert part['name']=='part_%04d.bin'%i and 0<part['bytes']<=4*1024**2
                local=target/part['name']
                client.download(remote+'/failed_checkpoint_salvage001/'+part['name'],str(local))
                assert local.stat().st_size==part['bytes'] and sha(local)==part['sha256']
                with local.open('rb') as source:stream.write(source.read())
                print(json.dumps(dict(verified_parts=i+1,total_parts=len(manifest['parts']))),flush=True)
            stream.flush();os.fsync(stream.fileno())
        assert archive.stat().st_size==journal['bytes'] and sha(archive)==journal['sha256']
        os.link(archive,target/'step2750.tar')
        atomic(out/'LOCAL_ACCEPTANCE.json',dict(status='EXACT_ORIGINAL_ARCHIVE_LOCAL_FULL_SHA_VERIFIED',archive_path=str(target/'step2750.tar'),original_journal=journal,provider_outcome='UNKNOWN_ORIGINAL_METADATA_404',provider_writes=0,new_optimizer_updates=0,release_performed=False))
    except BaseException as exc:
        h.protected_error(private,'SALVAGE_ERROR',exc)
        print(json.dumps(dict(error_type=type(exc).__name__,outcome='INSPECT_ORIGINAL_ATTEMPT_NO_REPLAY')),flush=True)
        raise SystemExit(1)
    finally:
        if runtime is not None:runtime.stop()


if __name__=='__main__':
    main()
