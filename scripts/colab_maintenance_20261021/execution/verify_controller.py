"""Actual immutable config/closure IO with synthetic ticket; no SDK or RPC."""
import copy
import json
from pathlib import Path
import sys
import time
from case_binding import ACT_CASE_SHA, ACT_OWNER, POLICY, read,sha,write
from build_binding import build
from controller import validate_binding

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'reports/colab_maintenance_20261021/execution'


def main():
    out=OUT/('validation_controller_'+str(time.time_ns()));out.mkdir()
    case_path=ROOT/'plans/act_time_20261021/EXECUTION_CASE_001.json';case=read(case_path)
    refs={k:dict(file_id='OFFLINE_NOT_A_PROVIDER_ID',sha256=case[k]['sha256'],bytes=case[k]['bytes']) for k in ('package','environment')}
    refs.update({k:dict(file_id='OFFLINE_NOT_A_PROVIDER_ID',sha256=v['sha256'],bytes=v['bytes']) for k,v in case['external_assets'].items() if isinstance(v,dict)})
    write(out/'refs.json',refs);write(out/'access.json',dict(expires_at_epoch=time.time()+3600,
        access_token='SYNTHETIC_OFFLINE_NOT_A_CREDENTIAL',scopes=['https://www.googleapis.com/auth/drive.readonly','https://www.googleapis.com/auth/drive.file']))
    build(case_path,out/'refs.json',out/'access.json',out/'never_created_attempt',out/'built_linux_binding.json')
    b=read(out/'built_linux_binding.json')
    # Adapt only filesystem roots for this Windows-only boundary test.
    for key in ('case_path','contract_path','namespace_path','access_path','attempt_dir','sdk_auth_seed'):
        value=b[key]
        if value.startswith('/mnt/'):
            b[key]=value[5].upper()+':'+value[6:]
    write(out/'binding.json',b)
    ticket=dict(status='ACT_TIME_MIN_SERVING_ADMITTED',owner_thread=ACT_OWNER,case_id=case['case_id'],
        case_sha256=ACT_CASE_SHA,contract_sha256=case['contract_sha256'],binding_sha256=sha(out/'binding.json'),
        policy_mode=POLICY,user_time_cap='NO_USER_CAP',user_CU_cap='NO_USER_CAP',accelerator='T4')
    write(out/'ticket.json',ticket);validate_binding(out/'binding.json',out/'ticket.json')
    refused=[]
    for key,value in [('owner_thread','ANOTHER_OWNER'),('case_sha256','0'*64),('binding_sha256','0'*64),
                      ('accelerator','L4'),('user_CU_cap',0),('status','PREPARED')]:
        wrong=dict(ticket);wrong[key]=value;path=out/('wrong_'+key+'.json');write(path,wrong)
        try:validate_binding(out/'binding.json',path)
        except ValueError:refused.append(key)
        else:raise AssertionError('Bad ticket admitted: '+key)
    if Path(b['attempt_dir']).exists():raise AssertionError('Read-only admission created attempt')
    receipt=dict(status='ACT_CONTROLLER_IMMUTABLE_BINDING_AND_TICKET_IO_PASS_NO_API',
        refused_before_API=refused,source_members=len(b['source_sha256']),actual_model_loads=0,
        actual_optimizer_updates=0,provider_calls=0,VM_calls=0,observed_epoch=time.time())
    write(out/'VERIFICATION.json',receipt);print(json.dumps(dict(receipt,artifact_directory=str(out))))


if __name__=='__main__':main()
