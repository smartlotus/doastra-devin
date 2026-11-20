"""Offline platform/data binding. Missing formal data always refuses execute."""
from pathlib import Path
from research.pi0_min_train_20261021.core import read,sha
from research.pusht_act_pool_20261021.portable_unit.manifest import digest,verify
from research.pusht_act_pool_20261021.portable_unit.dataset_adapter import validate_selection,check_stats
from research.pi0_min_train_20261021.core import write
from .data_transport import SCHEMA,validate_reference,verify_local_receipt


def static_check(project,assets):
    project=Path(project)
    for path,checksum in assets['host_ABI'].items():
        if sha(project/path)!=checksum:raise ValueError('Exact shared host ABI changed: '+path)
    namespace=assets['namespace']
    if sha(project/namespace['path'])!=namespace['sha256']:raise ValueError('Namespace bytes differ')
    value=read(project/namespace['path'])
    if value['line']!='pi0' or value['parent_id']!=namespace['parent_id']:raise ValueError('Wrong original namespace')
    if assets['public_base']['revision']!='6e245399ad403ccf02b8112b73cfdc2633068f38':raise ValueError('Wrong Base revision')
    if assets['credentials']['historical_R3_access_reused']:raise ValueError('Historical access forbidden')
    return dict(status='STATIC_ABI_ASSETS_BOUND',network_calls=0,credential_files_read=0)


def bind_delivered_data(delivery,unpacked,interface,transport_receipt_path=None):
    """Consume the mainline final receipt/status/path; never invent that schema."""
    delivery,unpacked=Path(delivery),Path(unpacked)
    required=('manifest.json','DATASET_PROVIDER_REF.json','ADMISSION_RECEIPT.json')
    if any(not (delivery/name).is_file() for name in required):
        raise FileNotFoundError('ACTUAL_MAINLINE_DATA_DELIVERY_MISSING: '+str(delivery))
    # Upstream explicitly retains ownership of these two not-yet-final fields.
    success=interface.get('admission_success_status');selection_path=interface.get('selection_asset')
    if not success or not selection_path:raise ValueError('Final mainline status/selection interface not yet supplied')
    ref=read(delivery/'DATASET_PROVIDER_REF.json');admission=read(delivery/'ADMISSION_RECEIPT.json')
    if ref.get('transport_schema')!=SCHEMA or interface.get('transport_schema')!=SCHEMA:
        raise ValueError('UNSUPPORTED_DATA_TRANSPORT_SCHEMA: exact ordered shards required; no single-object fallback')
    validate_reference(ref)
    if transport_receipt_path is None:raise ValueError('ACTUAL_PROVIDER_DESCRIPTOR_AND_REASSEMBLED_TAR_RECEIPT_REQUIRED')
    transport=verify_local_receipt(ref,transport_receipt_path)
    m=verify(unpacked);validate_selection(m,unpacked);check_stats(unpacked,m)
    checksum=sha(unpacked/'manifest.json')
    if checksum!=sha(delivery/'manifest.json') or checksum!=ref['manifest_sha256'] or checksum!=admission['manifest_sha256']:
        raise ValueError('Delivered/extracted/admitted manifest differs')
    if (admission['status']!=success
            or any(admission[k]!=v for k,v in [('registered',192),('new_attempted',32),('new_raw_audited',32),('old_raw_audited',112)])):
        raise ValueError('Full192 cohort/raw admission required')
    stats=digest(m['stats'])
    if any(x!=stats for x in (m['data']['normalization_sha256'],ref['normalization_sha256'],admission['normalization_sha256'])):
        raise ValueError('Exact base24 statistics identity differs')
    selection=(unpacked/selection_path).resolve();selection.relative_to(unpacked.resolve())
    if selection_path not in {x['relative_path'] for x in m['assets']}:raise ValueError('Selection absent from manifest whitelist')
    if sha(selection)!=admission['selection_sha256']:raise ValueError('Registered selection asset differs')
    if ref['manifest_contract_id']!=m['contract_id'] or ref['pool_contract_id']!=m['data']['pool_contract_id']:
        raise ValueError('Common pool/manifest identity differs')
    if any(ref[k]!=admission[k] for k in ('pool_contract_id','collection_contract_id')):
        raise ValueError('Cohort/admission identity differs')
    return dict(manifest_sha256=checksum,stats_sha256=stats,provider_ref=ref,
                admission_sha256=sha(delivery/'ADMISSION_RECEIPT.json'),source='ACTUAL_MAINLINE_DELIVERY',
                transport_verification=transport,transport_receipt_sha256=sha(transport_receipt_path))


def executable(template):
    if template.get('data') is None:raise ValueError('FORMAL_DATA_UNBOUND_NO_EXECUTION')
    validate_reference(template['data']['provider_ref'])
    if template.get('status')!='PUBLIC_ADMITTED_FRESH_RUNTIME':
        raise ValueError('Fresh operational admission required; template grants no run')
    return True


def finalize_data(project,case_template,host_template,delivery,unpacked,interface_path,output,transport_receipt_path=None):
    """One real-data finalization; still no credential refresh, ticket or launch."""
    project=Path(project).resolve();output=Path(output).resolve();output.relative_to(project)
    case,host=read(case_template),read(host_template)
    if case['data'] is not None or host['data'] is not None:raise ValueError('Use untouched prepared templates')
    data=bind_delivered_data(delivery,unpacked,read(interface_path),transport_receipt_path)
    manifest=read(Path(unpacked)/'manifest.json')
    data['unpacked_bytes']=sum(x['size_bytes'] for x in manifest['assets'])
    case['data']=data;case['status']='DATA_BOUND_WAIT_OPERATIONAL_ADMISSION'
    case['capacity']['min_free_bytes']=69793218560+data['provider_ref']['artifact']['bytes']+data['unpacked_bytes']
    case['case_id']=digest({k:v for k,v in case.items() if k!='case_id'})
    output.mkdir(parents=True,exist_ok=False)
    case_path=output/'CASE_DATA_BOUND.json';write(case_path,case)
    host.update(data=data,status='DATA_BOUND_WAIT_OPERATIONAL_ADMISSION',case_path=case_path.relative_to(project).as_posix(),case_sha256=sha(case_path))
    write(output/'HOST_DATA_BOUND.json',host)
    return dict(case=str(case_path),host=str(output/'HOST_DATA_BOUND.json'),data=data,
                credential_refreshes=0,VM_requests=0,execution_authorized=False)
