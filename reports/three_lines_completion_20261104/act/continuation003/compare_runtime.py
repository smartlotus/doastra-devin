"""Audit prospective027 runtime against actually deployed026 science source."""
import ast,difflib,hashlib,json,sys
from pathlib import Path
sys.dont_write_bytecode=True
H=Path(__file__).resolve().parent;ROOT=H.parents[3];A=ROOT/'reports/three_lines_completion_20261031/act/recovery026_native'
OLD=A/'input_visibility_diagnosis/transport029/prepared001/reconstructed001';NEW=A/'successor027/runtime'
def body(p):return p.read_text(encoding='utf8')
def dump(node):return ast.dump(node,include_attributes=False)
def funcs(s):return {n.name:n for n in ast.parse(s).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
checks={};diff=[]
for n in ('entry.py','evaluate_native.py','native.py','batch.py','core_native.py'):
 old,new=body(OLD/n),body(NEW/n);diff.extend(difflib.unified_diff(old.splitlines(True),new.splitlines(True),str((OLD/n).relative_to(ROOT)),str((NEW/n).relative_to(ROOT))))
 if n=='entry.py':checks['entire_entry_bootstrap_and_restore_unchanged']=old==new
 if n=='evaluate_native.py':
  fo,fn=funcs(old),funcs(new);checks['success_function_unchanged']=dump(fo['success'])==dump(fn['success'])
  loops=lambda f:[x for x in f.body if isinstance(x,ast.While)]
  checks['entire_scientific_episode_loop_unchanged']=dump(loops(fo['evaluate'])[0])==dump(loops(fn['evaluate'])[0])
  checks['event_writer_caps_unchanged']=dump(fo['event_writer'])==dump(fn['event_writer'])
 if n=='native.py':
  fo,fn=funcs(old),funcs(new)
  checks['native_all_classes_and_functions_except_qualification_metadata_unchanged']=all(dump(v)==dump(fn[k]) for k,v in fo.items() if k!='qualify')
  qo,qn=fo['qualify'],fn['qualify']
  calls=lambda f:[dump(x) for x in ast.walk(f) if isinstance(x,ast.Call) and isinstance(x.func,ast.Name) and x.func.id=='qualifier']
  checks['qualification_invocation_unchanged']=calls(qo)==calls(qn)
 if n=='batch.py':
  fo,fn=funcs(old),funcs(new)
  checks['bounded_factory_budget_cap_unchanged']=dump(fo['bounded_factory'])==dump(fn['bounded_factory'])
  checks['run_body_unchanged_except_admission_label']=old[old.index('def run('):].replace('ROOT_FROZEN_NATIVE_BATCH026','ROOT_FROZEN_NATIVE_BATCH027')==new[new.index('def run('):]
  for text in ('wall_seconds=2390','controls=prior_costs[\'controls\']+len(selected)*1000','physics_steps=prior_costs[\'physics_steps\']+len(selected)*50000','neural_queries=prior_costs[\'neural_queries\']+len(selected)*167','denominator=384','new_query_cap=4,native_fixture_seconds=180'):
   checks['scope_literal:'+text]=text in old and text in new
assert all(checks.values()),checks
(H/'RUNTIME026_TO027.diff').write_text(''.join(diff),encoding='utf8')
r=dict(status='DEPLOYED026_TO_PROSPECTIVE027_SCIENTIFIC_LOOP_AND_CAPS_IDENTICAL',checks=checks,differences=['Pair initial-state/pixel validation now includes inherited native and partial recovery units, with original recorded bytes.','Native qualification adds cumulative56+4 metadata and rejects stale counters; qualifier call unchanged.','Batch admission accepts schema027 and binds cumulative qualification to manifest; adds finite four-case reserve check.','Core terminal records inherited native commits separately from new commits; hooks and episode science unchanged.','New frontier wrapper validates source-bound actual029 acceptance/native artifacts against legacy025.'],provider_mount_proven=False,new_source027_files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in NEW.glob('*.py')})
(H/'SOURCE_COMPARISON.json').write_text(json.dumps(r,indent=2)+'\n');print(r['status'])
