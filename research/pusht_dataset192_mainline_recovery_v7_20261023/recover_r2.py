"""V7 process-frozen route; unchanged V6 verified buffered parts and TAR extraction."""
from pathlib import Path
import argparse,hashlib,io,json,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from research.pusht_dataset192_export_fix_20261023.download import save,sha
from research.pusht_dataset192_export_fix_20261023.sharded import SCHEMA
from research.pusht_dataset192_export_fix_20261023.readback_boundary import ReadbackBoundary
from research.pusht_dataset192_export_fix_20261023.recover_saved_v5 import read_and_extract
from research.pusht_dataset192_export_fix_20261023.buffered_get_v6 import BufferedPartsAPI
from research.pusht_dataset192_mainline_recovery_v7_20261023.route import FrozenRoute

def recover(binding,output,*,preflight_only=False):
    from research.pusht_dataset192_export_fix_20261023 import host_v4 as host
    from scripts.colab_maintenance_20261021.storage.mainline_access_v4 import export_mainline
    from scripts.colab_maintenance_20261021.storage.readonly_drive import create
    from scripts.colab_maintenance_20261021.runtime.capture import protect
    read=lambda p:json.loads(Path(p).read_bytes())
    if sha(ROOT/'research/pusht_dataset192_export_fix_20261023/recover_saved_v5.py')!='f7795dfbb42298b4e022de87e05758c10b5d97a8b94e0c571680a1b8245d6009':raise ValueError('Unchanged tested TAR extractor source required')
    b,inputs,_=host.validate(binding,require_access=False);run=Path(b['run_dir'])
    released=read(run/'CONTROLLER_FINAL.json')['release'];owned=read(run/'BINDING.json')
    final=read(run/'REMOTE_FINAL.json');ended=read(run/'REMOTE_JOB_EXIT.json')
    if (released['status']!='RELEASE_CONFIRMED' or ended['exit_code']!=0 or
            any(final[k]!=owned[k] or released[k]!=owned[k] for k in ('endpoint','notebook_uuid'))):
        raise ValueError('Exact saved child outcome/release required')
    admission=host.accept(final,inputs);ref=final['artifact']
    route=FrozenRoute(host.base_host.transport,export_mainline)
    output=Path(output).resolve();output.relative_to(ROOT/'reports/pusht_dataset192_mainline_recovery_v7_20261023')
    if output.exists():raise FileExistsError('Independent recovery output already exists')
    if preflight_only:
        return dict(status='REAL_PRODUCTION_ENTRY_PREFLIGHT_PASS_NO_NETWORK',route_binding=route.receipt(),source_parts=len(ref['parts']),tar_sha256=ref['artifact']['sha256'],release_confirmed=True,network_calls=0,VM_calls=0)
    output.mkdir(parents=True,exist_ok=False);private=output/'.private';private.mkdir();protect(private)
    initial=private/'initial_access.json';initial.write_bytes(Path(b['access_path']).read_bytes())
    save(output/'ROUTE_BINDING.json',route.receipt())
    boundary=ReadbackBoundary(initial,private,route.export,protect)
    def api():return create(ROOT/b['drive_transport_path'],b['original_drive_transport_sha256'],boundary.active,
                           session=route.session())
    save(output/'INTENT.json',dict(binding_sha256=sha(binding),source_final_sha256=sha(run/'REMOTE_FINAL.json'),
         source_release_sha256=sha(run/'CONTROLLER_FINAL.json'),VM_calls=0,provider_writes=0))
    boundary.ensure();raw=io.BytesIO();d=ref['descriptor']
    if not 0<d['bytes']<=256*1024:raise ValueError('Bounded actual descriptor required')
    if api().verify_bytes(d['file_id'],d['sha256'],d['bytes'],raw)!=d['bytes']:raise ValueError('Descriptor length differs')
    descriptor=json.loads(raw.getvalue())
    if descriptor.get('transport_schema')!=SCHEMA or descriptor['artifact']!=ref['artifact'] or descriptor['parts']!=ref['parts']:
        raise ValueError('Provider descriptor differs from saved final')
    (output/'DESCRIPTOR.json').write_bytes(raw.getvalue())
    def buffered():return BufferedPartsAPI(api,descriptor['parts'],output/'GET_EVIDENCE',read(boundary.active)['access_token'])
    proof=read_and_extract(descriptor,buffered,boundary,output/'SCIENTIFIC_METADATA',admission)
    result=dict(status='DATA192_SAVED_DATA_RECOVERED_FULL_READBACK_NO_VM',artifact=ref,admission=admission,
                full_readback=proof,release=released,VM_calls=0,provider_writes=0,
                readback_revision='V7_PROCESS_FROZEN_EXISTING_ROUTE',route_binding=route.receipt(),original_controller_failure_preserved=True,scientific_metadata=str(output/'SCIENTIFIC_METADATA'))
    save(output/'RESULT.json',result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--binding',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();print(json.dumps(recover(a.binding,a.output)))
