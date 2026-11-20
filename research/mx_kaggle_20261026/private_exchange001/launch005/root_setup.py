"""Offline MX declarations; export is an explicit root-only command."""
import argparse
from pathlib import Path
import uuid
from .launch import ROOT,HERE,read,sha,write
from research.mx_formal_archive_20261024 import access_producer as producer

COLD=ROOT/'reports/mx_kaggle_20261026/private_exchange001/packet010/cold'

def prepare(output,kernel_ref):
    if not kernel_ref.startswith('lotus30/') or len(kernel_ref.split('/'))!=2:
        raise ValueError('Exact root-owned kernel ref required')
    out=Path(output).resolve();out.relative_to(ROOT)
    out.mkdir(parents=True,exist_ok=False)
    nonce=uuid.uuid4().hex
    relative='.runtime/mx_formal_v1/private/launch005/'+nonce
    private=ROOT/relative
    contract=sha(COLD/'MX_CONTRACT.json')
    if contract!='f6060a1f5ef8c8e87cf36fa34712eb8b056b46e076af1040ef779dcab1cc17dd':
        raise ValueError('Original contract changed')
    registration=dict(line='mx01',owner_thread=producer.OWNER_THREAD,
        namespace_parent_id=producer.ENV_ID,namespace_manifest_sha256=producer.NAMESPACE_SHA,
        producer_sha256=sha(producer.__file__),scope_id='MX-LAUNCH005-'+nonce,
        owner_private_active_path=relative+'/guard/access.json',binding_state='BOUND',
        execution_contract_sha256=contract,data_manifest_sha256=sha(COLD/'inputs/data/manifest.json'),
        model_manifest_sha256=sha(COLD/'inputs/model/MODEL_MANIFEST.json'))
    producer.validate_registration(registration)
    write(out/'REGISTRATION.json',registration)
    host=dict(host_private=str(private/'exchange'),guard_active_path=str(private/'guard/access.json'),
        registration_path=str(out/'REGISTRATION.json'),namespace_path=str(ROOT/producer.NAMESPACE_REL),route_mode='AUTO_EXISTING')
    write(out/'HOST_TEMPLATE.json',host)
    cfg=read(HERE/'SETTINGS_TEMPLATE.json');cfg.update(kernel_ref=kernel_ref,nonce=nonce,logical_base='/mx/launch005/'+nonce)
    write(out/'SETTINGS.json',cfg)
    write(out/'PREPARED.json',dict(nonce=nonce,registration_sha256=sha(out/'REGISTRATION.json'),
        host_template_sha256=sha(out/'HOST_TEMPLATE.json'),settings_sha256=sha(out/'SETTINGS.json'),
        provider_calls=0,scientific_updates=500,scientific_episodes=24))
    return out

def export(output):
    # Root only. Original producer's immutable event intent prevents repeated POSTs.
    from research.act_time_mix_20261021.formal_v1.private_acl import exact
    out=Path(output).resolve();receipt=read(out/'PREPARED.json')
    if sha(out/'REGISTRATION.json')!=receipt['registration_sha256'] or sha(out/'HOST_TEMPLATE.json')!=receipt['host_template_sha256']:
        raise ValueError('Prepared owner changed')
    reg=read(out/'REGISTRATION.json');guard=ROOT/reg['owner_private_active_path']
    if guard.exists():raise FileExistsError('Existing owner slot; no repeated initial export')
    # ACL covers the whole new private tree before any short credential is copied.
    base=guard.parent.parent;base.mkdir(parents=True,exist_ok=False);exact(base,create=True)
    guard.parent.mkdir();exact(guard.parent,create=True)
    canonical=ROOT/producer.TARGET_REL
    boundary=dict(unit_open=False,pending_objects=0,scientific_write_inflight=False,
        unit_id='MX-LAUNCH005-BOOTSTRAP',previous_slot_sha256=sha(canonical))
    result=producer.export_mx01(out/'EXPORT.json',registration=reg,boundary=boundary,
        request_id='bootstrap_'+receipt['nonce'],event_kind='initial',minimum=3000,
        force_refresh=False,route_mode='AUTO_EXISTING')
    if result.get('status')!='MX01_ACCESS_V1_READY':raise RuntimeError('Original export failed; preserve receipt/no replay')
    if sha(canonical)!=result['access_sha256']:raise ValueError('Export bytes changed')
    with guard.open('xb') as stream:stream.write(canonical.read_bytes())
    exact(guard)
    if sha(guard)!=result['access_sha256']:raise ValueError('Owner slot full readback mismatch')
    write(out/'OWNER_SLOT.json',dict(path=str(guard),sha256=sha(guard),bytes=guard.stat().st_size,
        expires_at_epoch=result['expires_at_epoch'],registration_sha256=sha(out/'REGISTRATION.json')))
    return dict(status='ORIGINAL_SHORT_EXPORT_OWNER_SLOT_READY',owner_slot_receipt=str(out/'OWNER_SLOT.json'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','export']);p.add_argument('--output',required=True)
    p.add_argument('--kernel-ref');a=p.parse_args()
    if a.action=='prepare':print(prepare(a.output,a.kernel_ref))
    else:print(export(a.output))
