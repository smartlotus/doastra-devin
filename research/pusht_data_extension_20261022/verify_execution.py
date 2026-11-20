"""Targeted actual-file/controller checks; external CPU/provider work is not run."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from .runtime import m2_common as common
from . import controller

ROOT=Path(__file__).resolve().parents[2]
REPORT=ROOT/'reports/pusht_data_extension_20261022'


def check(value,message):
    if not value:raise ValueError(message)


def run():
    c=common.read(controller.PLAN/'EXECUTION_CONTRACT.json')
    permit=dict(continue_work=True,allow_root=True)
    args=dict(now=10**10,collection_started=0,lease_deadline=None,pending=[],cost=permit)
    check(common.root_reservation(**args)=='ADMIT','Old active/calendar cap survived')
    check(common.may_open(**args,token_expiry=args['now']+3600)=='ADMIT','Valid scope rejected')
    check(common.may_open(**args,token_expiry=args['now']+2699)!='ADMIT','Insufficient credential admitted')
    check(common.root_reservation(**dict(args,pending=[{}]))!='ADMIT','Raw backlog admitted')
    check(common.root_reservation(**dict(args,lease_deadline=args['now']+100))!='ADMIT','Real provider lease ignored')
    runtime=ROOT/'research/pusht_data_extension_20261022/runtime'
    sys.path.insert(0,str(runtime))
    import m2_collect_cloud as cloud
    scratch=ROOT/'.runtime/pusht_data_extension_20261022';scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch,prefix='execution_check_') as temporary:
        test=Path(temporary);old_local=controller.LOCAL;controller.LOCAL=test/'control';controller.LOCAL.mkdir()
        bootstrap=test/'fake_access.json';bootstrap.write_text(json.dumps(dict(access_token='FAKE_NOT_CREDENTIAL',expires_at_epoch=time.time()+3600,scopes=[])))
        try:archive,config_sha=controller.build_payload(c,dict(endpoint='FIXTURE_CPU',requested_wall=time.time()),bootstrap)
        finally:controller.LOCAL=old_local
        deploy=test/'deployment';cloud.unpack(archive,deploy,1024**2)
        check(common.sha(deploy/'CONFIG.json')==config_sha,'Real generated config bytes differ')
        cfg=common.read(deploy/'CONFIG.json')
        for name,expected in cfg['payload_members'].items():check(common.sha(deploy/name)==expected,'Real payload member drift')
        science=test/'science';cloud.unpack(ROOT/'.runtime/pusht_pool_a160_20261021_v1/saved_timing_revision003.tar',science,32*1024**2)
        child_cfg=dict(contract_path=str(deploy/'EXECUTION_CONTRACT.json'),package_path=str(science/'fixture_package'))
        common.write(test/'CHILD.json',child_cfg)
        env=dict(os.environ);env.pop('PYTHONPATH',None)
        child=subprocess.run([sys.executable,'-E','-B',str(deploy/'m2_child.py'),str(test/'CHILD.json'),'inspect'],
                             cwd=deploy,env=env,capture_output=True,text=True,timeout=30)
        check(child.returncode==0,'Real deployed child inspection failed: '+child.stderr[-500:])
        inspection=json.loads(child.stdout);check(inspection['registered_new']==32 and inspection['native_calls']==0,'Child inspection scope differs')
        # Closeout must preserve192 even when enough successes arrive before32.
        original_root=cloud.ROOT
        try:
            for count in (2,32):
                cloud.ROOT=test/('close_'+str(count));cloud.ROOT.mkdir()
                common.write(cloud.ROOT/'OWNER.json',dict(fixture=True))
                actor=object.__new__(cloud.Collector);actor.active_child=None;actor.history=common.read(controller.PLAN/'HISTORY_160.json')
                actor.contract=c;actor.cid=c['contract_id'];actor.phase='FIXTURE_NO_NATIVE';actor.boot_id='FIXTURE';actor.pending=[]
                actor.committed={u['root']:dict(row=dict(u,status='QUALIFIED',label_qualified=True)) for u in c['collection_units'][:count]}
                actor.opened=set(actor.committed);actor.put=lambda *a,**kw:dict(tier='FIXTURE_NO_PROVIDER')
                actor.close(None);closed=common.read(cloud.ROOT/'RESULT.json')
                check(len(closed['units'])==192,'Historical/full cohort denominator changed')
                check(closed['all32_attempted_and_audited']==(count==32),'Partial cohort promoted to complete')
                if count==2:check(closed['dataset_admission']=='INCOMPLETE_NOT_ADMITTED','Early48 promoted to dataset')
        finally:cloud.ROOT=original_root
        # Actual file publication and corruption refusal; S HTTP is the stubbed boundary.
        from .access_tick import serve
        from scripts.colab_maintenance_20261021.storage import mainline_access_v2 as service
        access=test/'canonical.json'
        access.write_text(json.dumps(dict(access_token='FAKE_NOT_CREDENTIAL',expires_at_epoch=time.time()+3600,
             scopes=['https://www.googleapis.com/auth/drive.readonly','https://www.googleapis.com/auth/drive.file'])))
        remote={};calls=[];corrupt=False
        def fake_export(audit_path,**kwargs):
            common.write(Path(audit_path),dict(external_boundary_fixture=True,force=kwargs['force_refresh']))
            return dict(status='MAINLINE_ACCESS_V2_READY',OAuth_refresh_POSTs=int(kwargs['force_refresh']),access_path=str(access),access_sha256=common.sha(access))
        def fake_sdk(op,source,target):
            calls.append(op)
            if op=='upload':remote[str(target)]=Path(source).read_bytes()
            else:Path(target).write_bytes(b'corrupt' if corrupt else remote[str(source)])
        allocation=dict(endpoint='FIXTURE_CPU')
        with patch.object(service,'export_mainline',fake_export):
            request=common.message(dict(contract_id=c['contract_id'],endpoint='FIXTURE_CPU',kind='qualify',request_id='qualify_1',
                    force_refresh=True,unit_seconds=2400,sync_seconds=180,pending=[],root=None))
            result=serve(request,allocation,c,test/'auth',fake_sdk)
            check(result['decision']['sync_allowed'] and result['refresh_completed'],'Real local slot publication path failed')
            corrupt=True
            request=common.message(dict(contract_id=c['contract_id'],endpoint='FIXTURE_CPU',kind='root',request_id='root_2036205000',
                    force_refresh=False,unit_seconds=2400,sync_seconds=180,pending=[],root=2036205000))
            failed=serve(request,allocation,c,test/'auth',fake_sdk)
            check(not failed['decision']['start_new_work'] and not failed['decision']['sync_allowed'],'Corrupt slot admitted')
            check(calls.count('upload')==1,'Identical cached immutable slot was rewritten')
    result=dict(status='PASS',checks=['no_artificial_time_CU_cap','real_lease_and_token_bounds','raw_backpressure',
        'actual_generated_payload_hashes','actual_clean_child_inspect','full192_closeout','partial_enough48_not_complete',
        'actual_slot_file_IO','corrupt_slot_refused','cached_slot_not_rewritten'],
        inspected_child=inspection,native_calls=0,VM_requests=0,real_OAuth_POSTs=0,external_provider_S_boundary_mocked=True)
    common.write(REPORT/'EXECUTION_LOCAL_VERIFICATION.json',result,replace=True)
    print(json.dumps(result))


if __name__=='__main__':run()
