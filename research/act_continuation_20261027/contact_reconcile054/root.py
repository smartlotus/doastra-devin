"""Append-only reconciliation of one actual CPU052 Save; never submits."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from research.act_continuation_20261027.contact_control053 import root as original
from research.act_continuation_20261027.execution036.observe import verify_source
BASE=original.BASE
OUT=ROOT/'reports/project_status_20261028/act_contact_reconcile054'
ACTUAL='lotus30/act-original-action-cpu-contact052'
ACTUAL_ID=141351252
read,sha,save=original.read,original.sha,original.save

def local_binding():
    op=BASE/'submission'
    s=read(op/'ACTUAL_SAVE_RESPONSE.json');intent=read(op/'INTENT.json');clock=read(op/'DISPATCH_CLOCK.json')
    if (type(s['kernelId']) is not int or s['kernelId']!=ACTUAL_ID or s['versionNumber']!=1 or s['ref'].removeprefix('/code/')!=ACTUAL):raise ValueError('ONLY_ORIGINAL_RETURNED_141351252_V1')
    if intent['ref']!=original.REF or intent['version']!=1 or intent['automatic_replay'] is not False:raise ValueError('ORIGINAL_REQUEST_INTENT_REQUIRED')
    if sha(BASE/'PLAN.json')!=intent['plan_sha256'] or sha(BASE/'rendered/act019_cloud026.ipynb')!=intent['notebook_sha256']:raise ValueError('ORIGINAL_PLAN_NOTEBOOK_CHANGED')
    plan=read(BASE/'PLAN.json')
    if (plan['source_sha256'],plan['science_plan_sha256'],plan['total_seconds'],plan['enable_gpu'],plan['enable_tpu'])!=(original.ARCHIVE_SHA,original.PLAN_SHA,1200,False,False):raise ValueError('FROZEN_CPU_PLAN_CHANGED')
    if clock['total_seconds']!=1200 or not isinstance(clock['submitted_at_epoch'],(int,float)) or not 0<clock['submitted_at_epoch']<=time.time():raise ValueError('ORIGINAL_DISPATCH_CLOCK_REQUIRED')
    unknown=read(op/'UNKNOWN.json')
    if unknown['status']!='UNKNOWN_RECONCILE_ONLY':raise ValueError('ORIGINAL_UNKNOWN_REQUIRED')
    paths=[op/x for x in ('ACTUAL_SAVE_RESPONSE.json','INTENT.json','DISPATCH_CLOCK.json','UNKNOWN.json')]+[BASE/'PLAN.json',BASE/'rendered/act019_cloud026.ipynb']
    return s,{str(p.resolve()):sha(p) for p in paths}

def proof(source_path):
    s,pins=local_binding();source_path=Path(source_path).resolve()
    verification=verify_source(read(source_path),s,read(BASE/'rendered/act019_cloud026.ipynb'))
    return dict(schema='ACT_CPU052_RETURNED_REF_RECONCILIATION054',requested_ref=original.REF,actual_ref=ACTUAL,kernel_id=ACTUAL_ID,version=1,local_original_files=pins,source_snapshot=str(source_path),source_snapshot_sha256=sha(source_path),verification=verification,automatic_resubmit=False,original_unknown_retained=True,original_dispatch_clock_retained=True,provider_calls_by_reconciler=0)

def reconcile(source_path,destination):
    dest=Path(destination).resolve();dest.relative_to(OUT.resolve())
    if dest.exists():raise FileExistsError('Append-only reconciliation')
    value=proof(source_path);dest.parent.mkdir(parents=True,exist_ok=True);save(dest,value)
    return dict(status='ACTUAL_RETURNED_ID_SOURCE_VERIFIED',receipt=str(dest),ref=ACTUAL,kernel_id=ACTUAL_ID,version=1)

def configured(receipt):
    receipt=Path(receipt).resolve();receipt.relative_to(OUT.resolve());value=read(receipt)
    if value!=proof(value['source_snapshot']):raise ValueError('RECONCILIATION_OR_ORIGINAL_EVIDENCE_CHANGED')
    spec=importlib.util.spec_from_file_location('_contact054_isolated053',original.__file__)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    # Only this private instance changes routing after all original evidence checks.
    m.BASE=BASE;m.REF=ACTUAL
    # Its observer still checks exact returned id/version and full notebook via036.
    return m

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['reconcile','observe','release']);p.add_argument('--source');p.add_argument('--receipt',required=True);p.add_argument('--destination');a=p.parse_args()
    if a.command=='reconcile':
        if not a.source:raise ValueError('Actual provider source snapshot required')
        return reconcile(a.source,a.receipt)
    if not a.destination:raise ValueError('Fresh destination required')
    dest=Path(a.destination).resolve();dest.relative_to(OUT.resolve())
    m=configured(a.receipt)
    if a.command=='release':return m.release(dest)
    return m.observer().observe(BASE/'submission/ACTUAL_SAVE_RESPONSE.json',BASE/'submission/DISPATCH_CLOCK.json',dest)

if __name__=='__main__':
    try:print(json.dumps(main()))
    except Exception as e:print(json.dumps(original.original.failure(e)));raise SystemExit(1) from None
