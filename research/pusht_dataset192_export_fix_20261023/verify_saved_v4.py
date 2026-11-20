"""Independent post-release GET-only full readback, bounded RAM, no VM calls."""
from pathlib import Path
import argparse
import io
import json
import sys
import time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from research.pusht_dataset192_export_fix_20261023.sharded import read_archive,SCHEMA
from research.pusht_dataset192_export_fix_20261023.boundary import credential,project,REQUIRED
from research.pusht_dataset192_export_fix_20261023.download import save,sha


def verify(binding,output):
    from research.pusht_dataset192_export_fix_20261023 import host_v4 as host
    from scripts.colab_maintenance_20261021.storage.mainline_access_v4 import export_mainline
    from scripts.colab_maintenance_20261021.storage.readonly_drive import create
    from scripts.colab_maintenance_20261021.runtime.capture import protect
    b,inputs,_=host.validate(binding,require_access=False);run=Path(b['run_dir'])
    read=lambda p:json.loads(Path(p).read_bytes())
    released=read(run/'RELEASE_BEFORE_FULL_READBACK.json');owned=read(run/'BINDING.json');final=read(run/'REMOTE_FINAL.json')
    if released['status']!='RELEASE_CONFIRMED' or any(final[k]!=owned[k] or released[k]!=owned[k] for k in ('endpoint','notebook_uuid')):
        raise ValueError('Exact released source required; no VM recovery here')
    admission=host.accept(final,inputs);ref=final['artifact']
    if ref.get('transport_schema')!=SCHEMA:raise ValueError('Explicit parts transport required')
    output=Path(output).resolve();output.relative_to(ROOT/'reports/pusht_dataset192_export_fix_20261023')
    output.mkdir(parents=True,exist_ok=False);private=output/'.private';private.mkdir();protect(private)
    from research.pusht_dataset192_export_fix_20261023.readback_boundary import ReadbackBoundary
    initial=private/'initial_access.json';initial.write_bytes(Path(b['access_path']).read_bytes())
    boundary=ReadbackBoundary(initial,private,export_mainline,protect)
    def api():
        return create(ROOT/b['drive_transport_path'],b['original_drive_transport_sha256'],boundary.active,
                      session=host.base_host.transport.plain_session())
    save(output/'INTENT.json',dict(binding_sha256=sha(binding),artifact=ref,VM_calls=0,local_large_cache=False))
    try:
        boundary.ensure();raw=io.BytesIO()
        count=api().verify_bytes(ref['descriptor']['file_id'],ref['descriptor']['sha256'],ref['descriptor']['bytes'],raw)
        if count!=ref['descriptor']['bytes'] or count>256*1024:raise ValueError('Bounded descriptor differs')
        descriptor=json.loads(raw.getvalue())
        if descriptor['artifact']!=ref['artifact'] or descriptor['parts']!=ref['parts']:
            raise ValueError('Provider descriptor and saved refs differ')
        proof=read_archive(descriptor,api,boundary)
        result=dict(status='DATA192_PORTABLE_ALL_PARTS_SAVED_READBACK_RELEASED',artifact=ref,admission=admission,
                    full_readback=proof,release=released,VM_calls=0,local_large_cache=False,
                    scientific_metadata=read(run/'SCIENTIFIC_METADATA_READBACK.json'))
        save(output/'RESULT.json',result);return result
    except Exception as exc:
        save(output/'FAILED.json',dict(status='POST_RELEASE_READBACK_INCOMPLETE',error_type=type(exc).__name__,
             original_run_preserved=True,provider_objects_preserved=True,VM_calls=0))
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--binding',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();print(json.dumps(verify(a.binding,a.output)))
