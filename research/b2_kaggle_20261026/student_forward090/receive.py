"""Independent on-disk validation; never executes or retries a model."""
import argparse
from pathlib import Path
import sys
import math
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from research.b2_kaggle_20261026.student_forward090 import worker as w

def receive(scope_path, output):
    s=w.fit.read(scope_path);q=w.plan();w.verify_sources(s)
    w.fit.require(s['plan_sha256']==w.PLAN_HASH and s['identity']==q['identity'],'Wrong scope model/plan')
    intent=w.fit.read(output/'INTENT.json')
    w.fit.require(intent['scope_sha256']==w.adapter.sha(scope_path),'Wrong execution intent scope')
    resource=w.fit.read(output/'RESOURCE_RECEIPT.json')
    w.fit.require(intent['resource_receipt_sha256']==w.adapter.sha(output/'RESOURCE_RECEIPT.json')
                  and intent['caller_authorization_claim']==resource and resource.get('authorized') is True
                  and resource.get('scope_sha256')==w.adapter.sha(scope_path) and resource.get('device')=='cuda',
                  'Wrong Root resource/scope binding')
    intents=sorted(output.glob('QUERY_*_INTENT.json'));results=sorted(output.glob('QUERY_*_RESULT.json'))
    w.fit.require(len(intents)<=300 and len(results)<=len(intents)<=len(results)+1,'Query cap, missing reservation or multiple pending reservations')
    rows=[]
    for i,p in enumerate(intents):
        r=w.fit.read(p);sample=q['requests'][i]
        w.fit.require(p.name==f'QUERY_{i:03d}_INTENT.json' and r==dict(index=i,sample_id=sample['sample_id'],sample_sha256=sample['sample_sha256'],reserved_queries=1,reserved_chunks=1),'Non-prefix or wrong reservation')
    for i,p in enumerate(results):
        r=w.fit.read(p);sample=q['requests'][i]
        w.fit.require(p.name==f'QUERY_{i:03d}_RESULT.json' and r['index']==i and r['sample_id']==sample['sample_id'] and r['sample_sha256']==sample['sample_sha256'] and r['confirmed_chunks']==1,'Non-prefix or wrong result')
        w.fit.require(len(r['raw_action'])==4 and all(math.isfinite(x) for x in r['raw_action']),'Malformed saved action')
        rows.append(r)
    supervisor=w.fit.read(output/'SUPERVISOR.json')
    w.fit.require(supervisor['scope_sha256']==w.adapter.sha(scope_path),'Wrong supervisor scope')
    w.fit.require(math.isfinite(supervisor['elapsed_seconds']) and supervisor['elapsed_seconds']>=0,'Invalid elapsed seconds')
    process=w.fit.read(output/'PROCESS.json')
    w.fit.require(process['scope_sha256']==w.adapter.sha(scope_path),'Wrong process scope')
    claim_path=output/'CHILD_CLAIM.json'
    claim=w.fit.read(claim_path) if claim_path.exists() else None
    if claim:
        w.fit.require(claim['scope_sha256']==w.adapter.sha(scope_path) and claim['pid']==process['pid']
                      and claim['deadline_monotonic']==intent['deadline_monotonic'],'Wrong child claim')
    w.fit.require(not intents or claim is not None,'Queries without child claim')
    complete=(supervisor['reason']=='EXITED' and supervisor['returncode']==0 and supervisor['elapsed_seconds']<=900
              and len(rows)==len(intents)==300)
    result=dict(status='INCOMPLETE_NO_REPLAY',reserved_queries=len(intents),confirmed_queries=len(rows),
                failed_or_unconfirmed_reservations=len(intents)-len(rows),supervisor=supervisor,
                scientific_evidence=False,caller_claim_is_not_execution_receipt=True)
    if complete:
        receipt=w.fit.read(output/'MODEL_EXECUTION_RECEIPT.json');pred=w.fit.read(output/'PREDICTIONS.json')
        env=w.fit.read(output/'ENVIRONMENT.json');w.check_environment(env,s['environment'])
        w.fit.require(receipt['status']=='COMPLETE_ACTUAL_FORWARD' and receipt['scope_sha256']==w.adapter.sha(scope_path)
                      and receipt['plan_sha256']==w.PLAN_HASH and receipt['identity']==q['identity']
                      and receipt['prediction_sha256']==w.adapter.sha(output/'PREDICTIONS.json')
                      and receipt['environment_sha256']==w.adapter.sha(output/'ENVIRONMENT.json')
                      and receipt['sources']==s['sources'] and receipt['input_member_sha256']==s['input_member_sha256']
                      and receipt['confirmed_queries']==receipt['confirmed_chunks']==300
                      and receipt['optimizer_updates']==receipt['native_calls']==receipt['teacher_queries']==0
                      and receipt['pid']==process['pid']==claim['pid']
                      and env['cuda']==s['environment']['cuda'] and env['device']==s['environment']['device_name']
                      and pred['rows']==rows,'Actual worker receipt differs')
        result.update(status='COMPLETE_WORKER_RECEIPT_VALIDATED',scientific_evidence=not s.get('synthetic_fixture',False),
                      prediction_sha256=receipt['prediction_sha256'],score=w.fit.score(q,pred),
                      limit='Trusted local worker-source/output provenance, not remote cryptographic hardware attestation. Development target remains absent.')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scope',type=Path,required=True);p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();w.write(a.output,receive(a.scope,a.run))
