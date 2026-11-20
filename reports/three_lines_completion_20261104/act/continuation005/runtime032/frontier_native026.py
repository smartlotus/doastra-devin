"""Prospective consumer of Root-accepted complete ACT026 native terminal bytes.

This separate adapter does not modify the frozen ACT026 worker/frontier loader.
The ACT031 successor extends only two things: a parent manifest that is itself an
accepted native terminal frontier is resolved recursively at the same parent025
layout, and the accepted030 status label is admitted alongside accepted029 and accepted031. Every
identity, byte, acceptance, terminal, cost and no-fabrication check is retained.
"""
import importlib.util,json
from pathlib import Path
H=Path(__file__).resolve().parent
def original():
 s=importlib.util.spec_from_file_location('act026_original_frontier_consumer',H/'frontier_legacy025.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def load(base,manifest_ref,contract,eligible,packet,source):
 import native
 f=original();base=Path(base);manifest=json.loads(f.checked(base,manifest_ref))
 assert manifest['schema']=='ACT026_NATIVE_TERMINAL_FRONTIER_V1' and manifest['source_packet_sha256']==packet
 assert manifest['original_contract_sha256']==native.digest(contract) and not manifest['original_unknown_replayed']
 parent=json.loads(f.checked(base/'parent025',manifest['parent_frontier']))
 if parent.get('schema')=='ACT026_NATIVE_TERMINAL_FRONTIER_V1':
  assert parent['acceptance']==manifest['parent_acceptance']
  previous,costs,_=load(base/'parent025',manifest['parent_frontier'],contract,eligible,packet,source)
 else:
  previous,costs,_=f.load(base/'parent025',manifest['parent_frontier'],manifest['parent_acceptance'],contract,eligible,packet,source)
 acceptance=json.loads(f.checked(base,manifest['acceptance']));scope=json.loads(f.checked(base,manifest['scope']))
 assert acceptance['status'] in ('ROOT_ACT026_EXACT_TERMINAL_NATIVE_EPISODES_VERIFIED','ROOT_ACT030_EXACT_TERMINAL_NATIVE_EPISODES_VERIFIED','ROOT_ACT031_EXACT_TERMINAL_NATIVE_EPISODES_VERIFIED') and acceptance['remote_terminal_verified']
 assert acceptance['original_unknown_no_replay']==['2036103200/home/24_7101','2036103204/home/24_7101']
 raw_files=acceptance['raw_files'];scopes=[name for name in raw_files if name.count('/')==1 and name.endswith('/FORMAL_SCOPE.json')];assert len(scopes)==1
 home=scopes[0].split('/')[0]
 for ref,key in [('scope','FORMAL_SCOPE.json'),('worker_terminal','formal_work/WORKER_TERMINAL.json'),('terminal_archive','FORMAL_TERMINAL.tar')]:
  assert {k:manifest[ref][k] for k in ('bytes','sha256')}==raw_files[home+'/'+key]
 assert scope['source']==source and scope['original_contract_sha256']==native.digest(contract)
 assert scope['formal_batch']['previous_committed']==list(previous)
 assert scope['formal_batch']['root_admission']['source_packet_sha256']==packet
 assert manifest['completed_units']==acceptance['completed_units']==eligible[len(previous):len(previous)+len(acceptance['completed_units'])]
 assert acceptance['formal_partition_after']==dict(accepted=31+len(previous)+len(manifest['completed_units']),unknown_no_replay=2,known_unexecuted=len(eligible)-len(previous)-len(manifest['completed_units']))
 terminal=json.loads(f.checked(base,manifest['worker_terminal']));archive=f.members(f.checked(base,manifest['terminal_archive']))
 assert terminal['scope_sha256']==native.digest(scope) and terminal['summary']['counts']['UNKNOWN_OPEN_NO_REPLAY']==2
 assert terminal['native_local_commits']==acceptance['native_commits'] and [r['unit'] for r in terminal['native_local_commits']]==manifest['completed_units']
 assert archive['FORMAL_SCOPE.json']==f.checked(base,manifest['scope'])
 for unit in manifest['completed_units']:
  folder=base/'native026/episodes'/native.digest(unit);record=native.validate_commit(folder,contract,unit)
  assert record==acceptance['native_commits'][manifest['completed_units'].index(unit)]
  files={p.name:p.read_bytes() for p in folder.iterdir() if p.is_file()}
  assert set(files)==set(native.FILES)|{native.COMMIT}
  prefix='work/evaluation/episodes/'+native.digest(unit)+'/'
  assert all(archive.get(prefix+name)==raw for name,raw in files.items())
  for key,counter in [('controls','control_entered'),('physics_steps','physics_reserved'),('neural_queries','query_entered')]:costs[key]+=record['row']['counters'].get(counter,0)
  previous[unit]=files
 assert list(previous)==eligible[:len(previous)] and len(previous)==acceptance['formal_partition_after']['accepted']-31
 return previous,costs,manifest
