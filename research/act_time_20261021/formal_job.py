"""Cloud scientific child after host staging; saves partial evidence on any failure."""
import argparse
import importlib.util
import json
import os
import tarfile
from pathlib import Path
from .formal_contract import file_sha, read, digest
from .formal_ledger import durable_new, Ledger
from .formal_evaluate import preflight, evaluate, event_writer
from .formal_audit import audit
from .formal_access import Worker,BoundaryPause,PROTOCOL


def archive_evidence(path,target):
    path=Path(path);target=Path(target)
    with tarfile.open(target,'x') as tf:
        for p in sorted(path.rglob('*')):
            if p.is_file() and p!=target and p.suffix!='.tar' and 'private' not in p.relative_to(path).parts:
                tf.add(p,arcname=p.relative_to(path).as_posix(),recursive=False)


def run(config_path):
    cfg=read(config_path);root=Path(cfg['package_root']).resolve();folder=Path(cfg['output']).resolve()
    contract=preflight(root/cfg['contract_path'],root)
    if file_sha(root/cfg['contract_path'])!=cfg['contract_sha256']:
        raise ValueError('Host/cloud contract differs')
    if cfg['task_id']!=contract['task'] or cfg['owner_thread']!=contract['owner_thread']:
        raise ValueError('Host/cloud owner differs')
    transport_path=Path(cfg['transport_path'])
    if file_sha(transport_path)!=cfg['transport_sha256']:raise ValueError('Drive source differs')
    spec=importlib.util.spec_from_file_location('act_formal_drive',transport_path)
    tr=importlib.util.module_from_spec(spec);spec.loader.exec_module(tr)
    auth=tr.ShortAuth(cfg['access_path']);api=tr.DriveAPI(auth);store=tr.Store(api,private=folder/'private')
    store.bind_namespace(read(cfg['namespace_path']),'act_time')
    folder.mkdir(parents=True,exist_ok=True)
    ledger=Ledger(folder,contract);ledger.next_unit()  # Refuse unresolved OPEN before any model load.
    attempt=folder/'attempts'/cfg['attempt_id'];attempt.mkdir(parents=True,exist_ok=False)
    event,counts=event_writer(attempt/'MODEL_EVENTS.jsonl')
    prefix=contract['task']+'-'+cfg['notebook_uuid'][:8]
    def upload(path,label):return store.put(path,'act_time',prefix+'-'+label,file_sha(path),path.stat().st_size)
    access_identity=dict(protocol=PROTOCOL,scope_id=contract['task'],owner_thread=contract['owner_thread'],
        contract_sha256=cfg['contract_sha256'],data_manifest_sha256=contract['bindings']['data_manifest']['sha256'],
        model_manifest_sha256=contract['bindings']['model_manifest']['sha256'],endpoint=cfg['endpoint'],
        notebook_uuid=cfg['notebook_uuid'],namespace_parent_id=read(cfg['namespace_path'])['parent_id'])
    def access_probe(request_id):
        path=attempt/'access_probes'/(request_id+'.json');durable_new(path,dict(access_identity,request_id=request_id))
        return upload(path,'access-probe-'+request_id)
    access=Worker(cfg['remote_base'],access_identity,auth,access_probe,
                  required_seconds=cfg['access_exchange']['required_validity_seconds'])
    probe=attempt/'PROVIDER_PROBE.json'
    durable_new(probe,dict(task=contract['task'],endpoint=cfg['endpoint'],contract_sha256=cfg['contract_sha256']))
    durable_new(attempt/'PROVIDER_PROBE_RECEIPT.json',upload(probe,'probe-'+cfg['attempt_id']))
    def publish_unit(directory,unit):
        target=directory/'payload.tar';archive_evidence(directory,target)
        return upload(target,'unit-'+digest(unit['id'])[:16])
    def publish_open(path,unit):
        receipt=upload(path,'open-'+digest(unit['id'])[:16])
        if receipt.get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK':
            raise ValueError('Durable OPEN not verified; native execution refused')
        durable_new(path.parent/'OPEN_PROVIDER.json',receipt)
    result=None;failure=None
    try:
        from .formal_model import load
        from .formal_native import Native
        from .formal_qualify import qualify
        access.boundary('qualification')
        prefix_intent=attempt/'QUALIFICATION_OPEN.json'
        durable_new(prefix_intent,dict(contract_sha256=cfg['contract_sha256'],notebook_uuid=cfg['notebook_uuid'],
                    formal_units_opened=0,prefix_plan=contract['bindings']['qualification_plan']['sha256']))
        durable_new(attempt/'QUALIFICATION_OPEN_PROVIDER.json',upload(prefix_intent,'qualification-open'))
        model,stats,identity=load(contract,root,event)
        qualification=qualify(root,contract,attempt/'qualification',model,stats,identity)
        durable_new(attempt/'QUALIFICATION_RESULT_PROVIDER.json',upload(attempt/'qualification/RESULT.json','qualification-result'))
        result=evaluate(contract,folder,model,stats,identity,
                        lambda event:Native(root/contract['bindings']['native_package']['path'],event),publish_unit,publish_open,
                        before_unit=access.boundary)
        audited=audit(folder,contract)
        durable_new(attempt/'AUDIT.json',audited)
        result=dict(status='FORMAL36_COMPLETE' if audited['scientific_complete'] else 'PAUSED_AT_UNIT_BOUNDARY',
                    audit=audited,model_counts=counts,actual_optimizer_updates=0,
                    qualification={k:qualification[k] for k in ('status','identity','counts','source_result_sha256')})
    except BoundaryPause:
        result=dict(status='PAUSED_AT_UNIT_BOUNDARY',ledger=ledger.summary(),model_counts=counts,actual_optimizer_updates=0)
    except BaseException as exc:
        failure=exc
        result=dict(status='TECHNICAL_FAILURE_PRESERVE_UNKNOWN',error_type=type(exc).__name__,
                    model_counts=counts,actual_optimizer_updates=0,ledger=ledger.summary())
        # Keep exception diagnostics in the scientific package, never access contents.
        import traceback
        (attempt/'FAILURE.txt').write_text(traceback.format_exc(),encoding='utf8')
    finally:
        durable_new(attempt/'LOCAL_RESULT.json',result)
        target=folder.parent/(folder.name+'-'+cfg['attempt_id']+'-final.tar');archive_evidence(folder,target)
        receipt=upload(target,'final-'+cfg['attempt_id'])
        durable_new(attempt/'FINAL.json',dict(result,artifact=receipt,endpoint=cfg['endpoint'],
                    notebook_uuid=cfg['notebook_uuid'],contract_sha256=cfg['contract_sha256'],
                    release='HOST_MUST_CONFIRM',provider_commit=True))
    if failure is not None:raise failure


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True)
    run(p.parse_args().config)
