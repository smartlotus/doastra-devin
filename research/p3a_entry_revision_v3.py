"""Explicit frozen wrapper consuming one append-only shared entry revision.

Original campaign contract and strict loader remain unchanged on disk. Only
the exact entry hash in this signed-by-hash ticket is substituted here.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from research import p3a_campaign_v3 as campaign
from research.bounded_evidence_io import write_json as write
from research.matched_labeler.budget import read
from research.matched_labeler.packet import canonical


def load_revision():
    c=read(campaign.PLAN/'CONTRACT.json');ticket=read(campaign.PLAN/'RUNTIME_ENTRY_REVISION_001.json')
    digest=hashlib.sha256(canonical({k:v for k,v in c.items() if k!='digest'}).encode()).hexdigest()
    if digest!=c['digest'] or ticket['base_contract_digest']!=digest:raise ValueError('Entryrevisionbaseidentity')
    if campaign.sha(__file__)!=ticket['wrapper_sha256']:raise ValueError('Frozenwrapperidentity')
    entry=str(campaign.ROOT/'scripts/run.ps1')
    if ticket['old_entry_sha256']!=c['source_sha256'][entry]:raise ValueError('Entryrevisionoldidentity')
    for p,h in c['source_sha256'].items():
        expected=ticket['new_entry_sha256'] if p==entry else h
        if campaign.sha(p)!=expected:raise ValueError('Strictsourceidentity:'+p)
    if campaign.sha(ticket['frozen_entry_path'])!=ticket['old_entry_sha256']:raise ValueError('Originalentryproof')
    return c


def launch():
    c=load_revision()
    if campaign.RUN.exists() or (campaign.ROOT/'STOP').exists():raise RuntimeError('Newrunonly;noUNKNOWNreplay')
    folder=campaign.HOST/'1';request=folder/'REQUEST.json'
    write(request,dict(module='research.p3a_entry_revision_v3',args=['supervise'],log=str(folder/'supervisor.log'),contract_digest=c['digest']))
    result=subprocess.run(['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',str(campaign.ROOT/'scripts/fte_detach.ps1'),'-Request',str(request)],capture_output=True,text=True,timeout=30)
    if result.returncode:raise RuntimeError('Dispatchunknown:'+result.stderr)
    return dict(status='DISPATCHED_NOT_COMPLETION',reply=result.stdout)


def supervise():
    import psutil
    c=load_revision();folder=campaign.HOST/'1';start=time.monotonic()
    with (folder/'native.log').open('xb') as log:
        child=subprocess.Popen([sys.executable,'-u','-B','-m','research.p3a_entry_revision_v3','worker'],cwd=campaign.ROOT,stdout=log,stderr=subprocess.STDOUT)
        created=psutil.Process(child.pid).create_time();write(folder/'CHILD.json',dict(pid=child.pid,created=created,run=str(campaign.RUN),contract_digest=c['digest']))
        expired=False
        try:code=child.wait(timeout=max(.001,c['total_s']-(time.time()-c['start_wall'])))
        except subprocess.TimeoutExpired:expired=True;child.kill();code=child.wait()
    record=dict(exit_code=code,expired=expired,pid=child.pid,created=created,wall_s=time.monotonic()-start,contract_digest=c['digest']);write(folder/'SUPERVISION.json',record);return record


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['launch','supervise','worker','check']);a=p.parse_args()
    if a.action=='launch':result=launch()
    elif a.action=='supervise':result=supervise()
    elif a.action=='worker':
        # In-memory dependency injection is explicit, ticket-bound and local
        # to this new wrapper; original strict loader is not edited or bypassed.
        campaign.load=load_revision;result=dict(status=campaign.run())
    else:result=dict(status='PASS_STRICT_ENTRY_REVISION',digest=load_revision()['digest'])
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
