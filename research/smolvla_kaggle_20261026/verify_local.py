"""Real packet readback and bounded negative admission checks; zero scientific calls."""
import ast
import json
from pathlib import Path
from .packet import ROOT, REPORT, read, sha, safe_name, unpack, hydrate_inputs
from .resume_entry import preflight

def main():
    dest=REPORT/'clean_restore001';packet=REPORT/'continuation001.tar'
    result=preflight(dest)
    assert result['pass'] and result['missing_input_count']==79
    runtime=preflight(dest,True)
    assert not runtime['pass'] and any('missing original runtime interface' in x for x in runtime['errors'])
    rejected=[]
    for name in ('../escape','/absolute','C:/escape','a\\escape'):
        try:safe_name(name)
        except ValueError:rejected.append(name)
    assert len(rejected)==4
    try:unpack(packet,dest,read(REPORT/'PACKET_001.json')['sha256'])
    except FileExistsError:overwrite_refused=True
    else:raise AssertionError('Existing destination accepted')
    try:hydrate_inputs(packet,dest)
    except ValueError:wrong_input_refused=True
    else:raise AssertionError('Wrong input archive accepted')
    # Audit the unchanged actual worker implementation, not an invented resume simulation.
    text=(dest/'research/smolvla_cloud/worker.py').read_text()
    tree=ast.parse(text)
    pilot=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Pilot')
    functions={n.name:ast.get_source_segment(text,n) for n in pilot.body if isinstance(n,ast.FunctionDef)}
    assert "saved['spent_s']=s['spent_s']" in functions['execute']
    assert "if output.exists():return read(output)" in functions['validate']
    assert 'if result_path.exists():return read(result_path)' in functions['episode']
    payload={'status':'LOCAL_PACKET_READBACK_PASS_CLOUD_NOT_RUN',
      'packet':{'bytes':packet.stat().st_size,'sha256':sha(packet)},'integrity':result,
      'runtime_refusal_errors':runtime['errors'],'unsafe_paths_rejected':rejected,
      'existing_destination_refused':overwrite_refused,'wrong_input_archive_refused':wrong_input_refused,
      'frozen_worker_static_checks':['final spent_s retained','existing validation skipped','existing episode skipped'],
      'expensive_capsule_audit_reused':'reports/smolvla_recovery_20261025/CAPSULE_AUDIT.json',
      'provider_calls':0,'neural_calls':0,'optimizer_updates':0,'native_calls':0,
      'uncovered':['actual source archive hydration (local archive absent)','fresh L4 strict model restore',
                   'shared private boundary exchange and durable provider write','native runtime execution']}
    (REPORT/'LOCAL_VERIFICATION_001.json').write_text(json.dumps(payload,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in payload.items() if k!='runtime_refusal_errors'},indent=2))

if __name__=='__main__':main()
