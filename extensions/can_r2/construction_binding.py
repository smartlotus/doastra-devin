"""Validate actual public T0 artifacts; never fabricates a shared admission."""
from pathlib import Path
import hashlib
import json


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def load_binding(root,report):
    root=Path(root).resolve();report=Path(report)
    b=json.loads((report/'PUBLIC_TRANSFER_BINDING.json').read_text())
    if b['schema']!='doastra.can.public_transfer_binding.v1':raise ValueError('Can public transfer binding required')
    def exact(item):
        p=(root/item['path']).resolve();p.relative_to(root)
        if digest(p)!=item['sha256']:raise ValueError('Public binding artifact drift')
        return p
    t0path=exact(b['t0']);t0=json.loads(t0path.read_text())
    if t0.get('schema')!='doastra.drive.t0.v1' or t0.get('status')!='T0_PASS':raise ValueError('Actual public T0_PASS required, not a fixture/mount/credential')
    refresh=t0['independent_process_refresh_result']
    if t0['login_result'].get('saved_real_login') is not True or refresh.get('exit_code')!=0 or refresh.get('status')!='DRIVE_API_ACCESS_OK' or refresh.get('separate_process') is not True:raise ValueError('Actual login and separate refresh evidence required')
    probe=t0['probe_receipt'];existing=t0['existing_input_receipt']
    if probe.get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK' or not 0<probe.get('bytes',0)<=4096:raise ValueError('Actual bounded provider probe required')
    if existing.get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK' or existing.get('content_verification_required') is not False:raise ValueError('T0 old-input bytes must have been independently read')
    if existing.get('bytes')!=34088960 or existing.get('sha256')!='6cf319965ab52bbeb48c49dd918c0f3e9496070478405921738956ec85057378':raise ValueError('T0 exact old-input qualification differs')
    source=exact(b['source'])
    if source.suffix!='.py' or b['source']['sha256']!=t0['source_sha256']['drive_transport.py']:raise ValueError('Public source must match tested T0 source')
    namespace=exact(b['namespace']);ns=json.loads(namespace.read_text())
    if ns.get('schema')!='doastra.drive.namespace.v1' or ns.get('line')!='can' or ns.get('app_property_key')!='doastra_line' or ns.get('app_property_value')!='can':raise ValueError('Exact existing Can namespace required')
    envpath=exact(b['environment']);environment=json.loads(envpath.read_text())
    if environment.get('bytes')!=365117440 or environment.get('sha256')!='db1accf72b29bcec5a89008f8d3edd48170f17a1b479070d34664e05400b9db2' or not environment.get('file_id'):raise ValueError('Exact Can environment binding required')
    if environment.get('tier') not in ['UNIQUE_PATH_METADATA_BINDING_NOT_CONTENT_READBACK','PROVIDER_API_FULL_BYTE_SHA256_READBACK']:raise ValueError('Explicit environment resolution tier required')
    storage=dict(kind='PUBLIC_DRIVE_API_V1',source_file=source.relative_to(root).as_posix(),source_sha256=digest(source),namespace_sha256=digest(namespace),namespace_parent_id=ns['parent_id'],t0_sha256=digest(t0path),environment={k:environment[k] for k in ['file_id','bytes','sha256','tier']},token_private_path='/content/.doastra_private/can_construction/access_only.json')
    auxiliary={'DRIVE_NAMESPACE_CAN.json':b['namespace'],'PUBLIC_T0_ADMISSION.json':b['t0']}
    return storage,auxiliary
