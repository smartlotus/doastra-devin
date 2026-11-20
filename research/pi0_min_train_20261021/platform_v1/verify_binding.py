"""Offline exact assets/ABI checks and refusal of every data-unbound entry."""
import argparse
import json
from pathlib import Path
import sys
from .binding import static_check,executable,bind_delivered_data
from .cloud import configuration
from research.pi0_min_train_20261021.core import read,sha,write


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True)
    p.add_argument('--host',default='SCIENCE_HOST_TEMPLATE_002.json')
    p.add_argument('--case',default='SCIENCE_PLATFORM_CASE_002.json');a=p.parse_args()
    project=Path.cwd();network=[];secret=[]
    def audit(event,args):
        if event=='socket.connect':network.append(event);raise AssertionError('No network in prepared binding check')
        if event=='open' and isinstance(args[0],str):
            path=args[0].replace('\\','/').lower()
            if '/.runtime/drive_transport_20261021/private/' in path or '/.runtime/colab_cli_20261020/private/' in path:
                secret.append('private_path');raise AssertionError('No credential reads in preparation')
    sys.addaudithook(audit)
    plan=project/'plans/pi0_min_train_20261021'
    assets=read(plan/'SCIENCE_PLATFORM_ASSETS_002.json');static_check(project,assets)
    for name,digest in read(plan/a.host)['source_sha256'].items():
        if sha(project/name)!=digest:raise ValueError('Prepared host source closure differs: '+name)
    from .host import validate
    for call in [lambda:validate(plan/a.host),
                 lambda:executable(read(plan/a.host)),
                 lambda:configuration(plan/a.case)]:
        try:call()
        except ValueError as e:assert 'UNBOUND' in str(e)
        else:raise AssertionError('Unbound data reached execution')
    interface=read(project/assets['data_handoff']['path'])
    assert interface['admission_success_status']=='PASS_FULL192_AUDIT_PORTABLE96_BASE24_STATS'
    assert interface['selection_asset']=='data/SELECTION_24_96.json'
    delivery=project/'deliverables/pusht_dataset192_20261022'
    present=all((delivery/name).is_file() for name in ('manifest.json','DATASET_PROVIDER_REF.json','ADMISSION_RECEIPT.json'))
    if not present:
        try:bind_delivered_data(delivery,delivery,interface)
        except FileNotFoundError:pass
        else:raise AssertionError('Missing delivery was accepted')
    assert not network and not secret
    result=dict(status='STATIC_PLATFORM_BOUND_UNBOUND_EXECUTION_REFUSED',
      assets_sha256=sha(plan/'SCIENCE_PLATFORM_ASSETS_002.json'),host_template_sha256=sha(plan/a.host),
      case_sha256=sha(plan/a.case),data_interface_sha256=sha(project/assets['data_handoff']['path']),
      actual_delivery_files_present=present,actual_data_reader_executed=False,
      actual_network_calls=0,actual_credential_reads=0,actual_VM_calls=0,actual_model_calls=0,
      data_dependency='deliverables/pusht_dataset192_20261022 three actual files plus provider archive/full reader validation')
    write(a.output,result);print(json.dumps(result))

if __name__=='__main__':main()
