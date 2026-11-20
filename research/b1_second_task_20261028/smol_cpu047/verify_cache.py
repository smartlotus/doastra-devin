"""Offline counterexamples for duplicate dependency requests; no real networking."""
from pathlib import Path
import importlib.util, json, sys, types, time
ROOT=Path(__file__).resolve().parents[3]
SOURCE=Path(__file__).with_name('resolve.py')
spec=importlib.util.spec_from_file_location('resolve047_offline',SOURCE)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
FIXTURE=ROOT/'.runtime/smol_cpu047/offline_request_test'
FIXTURE.mkdir(parents=True,exist_ok=False)
m.REP=FIXTURE
(FIXTURE/'SOURCE_SHA256.json').write_text('{"metadata_files":[]}',encoding='utf8')
(FIXTURE/'COMMANDS.jsonl').write_text('',encoding='utf8')
m.DEADLINE=time.monotonic()+60
m.time.sleep=lambda seconds:None
calls=[]
def fake(cmd,**kwargs):
    calls.append(cmd)
    Path(cmd[cmd.index('-o')+1]).write_text('{"offline_fixture":true}',encoding='utf8')
    return types.SimpleNamespace(returncode=56 if len(calls)<3 else 0,stderr='SYNTHETIC offline failure' if len(calls)<3 else '')
m.subprocess.run=fake
# Two transient failures then success; repeated dependency reads reuse success.
assert m.fetch('offline-fixture','1')=={'offline_fixture':True}
assert len(calls)==3
assert m.fetch('offline-fixture','1')=={'offline_fixture':True}
assert len(calls)==3
# Even if in-memory cache is lost, recorded three-request cap prevents a fourth.
m.MEMORY_CACHE.clear()
try:m.fetch('offline-fixture','1')
except RuntimeError as e:assert 'cap exhausted' in str(e)
else:raise AssertionError('Fourth request admitted')
assert len(calls)==3
# Repeated incoming edges do not create duplicate queued work.
m.queue.clear();m.chosen.clear();m.constraints.clear();m.extras.clear()
m.add('offline-fixture>=1','parent');m.add('offline-fixture>=1','parent')
assert m.queue==['offline-fixture']
print(json.dumps(dict(scope='SYNTHETIC OFFLINE request-control test only; no native/package or real network acceptance',cases_passed=3,real_network_requests=0,synthetic_transport_calls=len(calls))))
