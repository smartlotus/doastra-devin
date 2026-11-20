"""Root-only bounded exact-version reads feeding the unchanged MX host hook."""
import argparse
import json
from pathlib import Path
import subprocess
import time
from .launch import ROOT,read,sha,write
from ..launch004.host_hook import Hook

class ReadFailure(Exception):pass

TERMINAL={'COMPLETE','ERROR','CANCELLED','CANCELED','CANCEL_ACKNOWLEDGED'}

def verify(view,submission,notebook):
    from research.b1_exposure_screen_20261025.provider_readback import code_identity
    expected=code_identity(notebook)
    for key in ('before','after'):
        item=view[key];m=item['metadata']
        if (m['id']!=submission['kernel_id'] or m['currentVersionNumber']!=submission['version']
            or m['ref'].removeprefix('/code/')!=submission['ref']
            or code_identity(json.loads(item['blob']['source']))!=expected):
            raise ValueError('Exact provider source/version mismatch')

def markers(event):
    if not isinstance(event,dict) or not isinstance(event.get('data'),str):return []
    result=[]
    for line in event['data'].splitlines():
        try:value=json.loads(line)
        except ValueError:continue
        if isinstance(value,dict) and set(value) in ({'mx_boot'},{'mx_boundary_request_id'}):result.append(json.dumps(value))
    return result

def poll(base):
    # Called in a disposable SDK process with an external 60 second deadline.
    from research.kaggle_adapter_20261024.account import authenticated_api
    from research.b1_remaining_kaggle_20261025.session_termination_probe import sdk_snapshot
    api=authenticated_api();s=read(base/'lifecycle/SUBMISSION.json');f=read(base/'FROZEN.json')
    if sha(base/'notebook.ipynb')!=f['notebook_sha256']:raise ValueError('Frozen notebook changed')
    nb=read(base/'notebook.ipynb');view=sdk_snapshot(api,s);verify(view,s,nb)
    found=[];start=time.monotonic()
    with api.build_kaggle_client() as client:
        h=client._http_client;h._init_session()
        from requests.adapters import HTTPAdapter
        h._session.mount('https://',HTTPAdapter(max_retries=0))
        if h._endpoint.rstrip('/')!='https://api.kaggle.com':raise ValueError('Production endpoint required')
        headers=dict(h._session.headers);headers['Accept']='text/event-stream, */*';headers.pop('Content-Type',None)
        with h._session.get(h._endpoint.rstrip('/')+'/v1/kernels/logs/stream/'+s['ref'],
            params={'versionLabel':'v'+str(s['version'])},headers=headers,auth=h._session.auth,
            stream=True,verify=True,allow_redirects=False,timeout=(10,10)) as response:
            response.raise_for_status();media=response.headers.get('Content-Type','').split(';')[0].lower()
            if media=='application/json':
                raw=b''
                for chunk in response.iter_content(65536):
                    raw+=chunk
                    if len(raw)>8*1024*1024:raise ValueError('Log byte limit')
                events=json.loads(raw)
                if not isinstance(events,list):raise ValueError('Original log event array required')
                for event in events:found.extend(markers(event))
            elif media=='text/event-stream':
                size=0
                try:
                    for line in response.iter_lines(chunk_size=1,decode_unicode=True):
                        size+=len(line or '')
                        if size>8*1024*1024 or time.monotonic()-start>15:break
                        if not line or not line.startswith('data:'):continue
                        data=line[5:].strip()
                        if data=='END_OF_LOG':break
                        try:found.extend(markers(json.loads(data)))
                        except ValueError:continue
                        # Return the currently available prefix; repeated prefixes are deduplicated by host.
                        # Continue through replayed earlier requests to see later boundaries.
                except __import__('requests').exceptions.RequestException:
                    if not found:raise
            else:raise ValueError('Unsupported original log media')
    after=sdk_snapshot(api,s);verify(after,s,nb)
    return dict(status=after['status']['status'],source_verified=True,submission=s,markers=found)

def run(base,prepared,output,sdk_python):
    base=Path(base).resolve();prepared=Path(prepared).resolve();out=Path(output).resolve()
    cfg=read(base/'CONFIG.json');f=read(base/'FROZEN.json');s=read(base/'lifecycle/SUBMISSION.json')
    p=read(prepared/'PREPARED.json')
    if sha(base/'CONFIG.json')!=f['config_sha256'] or cfg['nonce']!=p['nonce'] or s['ref']!=cfg['kernel_ref']:
        raise ValueError('Exact prepared/submitted identity required')
    if sha(prepared/'HOST_TEMPLATE.json')!=p['host_template_sha256']:raise ValueError('Host template changed')
    # One writer per owner nonce, irrespective of observer output directory. Never remove or take over.
    claim=prepared/'OBSERVER_CLAIM.json'
    write(claim,dict(nonce=cfg['nonce'],submission=s,output=str(out),pid=__import__('os').getpid()))
    out.mkdir(parents=True,exist_ok=False)
    hook=Hook(ROOT,base/'CONFIG.json',f['config_sha256'],prepared/'HOST_TEMPLATE.json',p['host_template_sha256'],out/'BOUND_HOST.json')
    seen=set();pending=set();number=0;delay=30
    with (out/'EVENTS.jsonl').open('x',encoding='utf-8') as log:
        while time.time()<cfg['not_after_epoch']:
            number+=1
            try:
                child=subprocess.run([sdk_python,'-B','-m',__package__+'.observer','--poll',str(base)],
                    cwd=ROOT,capture_output=True,text=True,timeout=min(60,max(1,cfg['not_after_epoch']-time.time())))
                if child.returncode:raise ReadFailure('Read subprocess failed; no logs trusted')
                value=json.loads(child.stdout)
                if value.get('source_verified') is not True or value.get('submission')!=s:raise ValueError('Read identity changed')
                write(out/f'POLL_{number:04}.json',value)
                for line in value['markers']:
                    if line in seen:continue
                    answer=hook.observe_verified_line(line);seen.add(line)
                    parsed=json.loads(line)
                    if 'mx_boundary_request_id' in parsed:pending.add(parsed['mx_boundary_request_id'])
                    log.write(json.dumps(dict(event='ORIGINAL_HOOK',result=answer))+'\n');log.flush()
                if value['status'].upper() in TERMINAL:
                    write(out/'TERMINAL.json',dict(status=value['status'],submission=s,source_verified=True,scientific_acceptance=False));return
            except (subprocess.TimeoutExpired,ReadFailure,json.JSONDecodeError) as error:
                log.write(json.dumps(dict(event='READ_UNKNOWN',error_type=type(error).__name__))+'\n');log.flush()
            until=min(time.time()+delay,cfg['not_after_epoch'])
            while time.time()<until:
                for rid in tuple(pending):
                    answer=hook.tick(rid)
                    log.write(json.dumps(dict(event='ORIGINAL_TICK',request_id=rid,result=answer))+'\n');log.flush()
                    if answer in {'ACTIVE_CONFIRMED','ALREADY_CONFIRMED'}:pending.remove(rid)
                time.sleep(min(1 if pending else 5,max(0,until-time.time())))
            delay=30  # Original exchange deadline is 120s; do not grow beyond 30s.
    write(out/'DEADLINE.json',dict(status='OBSERVATION_DEADLINE_NO_REPLAY',scientific_acceptance=False,release_verified=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--poll');p.add_argument('--base');p.add_argument('--prepared');p.add_argument('--output');p.add_argument('--sdk-python')
    a=p.parse_args()
    if a.poll:print(json.dumps(poll(Path(a.poll))))
    else:run(a.base,a.prepared,a.output,a.sdk_python)
