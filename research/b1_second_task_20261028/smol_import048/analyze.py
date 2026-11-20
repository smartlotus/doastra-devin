"""Offline candidate generator. Never imports target packages or installs anything.

Eager local import graph includes package initializers and conditional imports.
Deferred imports are recorded, not silently equated with executed imports.
Third-party internals absent locally at selected versions remain UNKNOWN.
"""
from pathlib import Path
import ast, email, hashlib, importlib.metadata as md, json, shutil, sys, zipfile
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT/'reports/b1_second_task_20261028/smol_import048'
OLD = ROOT/'reports/b1_second_task_20261028/smol_cpu047'
WHEEL = ROOT/'webhelp/old/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/environment_payload/lerobot-0.4.4-1doastra565be0384b32-py3-none-any.whl'
EXPECTED = 'f701eac90cb37adf47460761883a22f8244f0d1ba12d61ab2d99c42e291d3865'
ALIASES = {'PIL':'pillow','cv2':'opencv-python-headless','yaml':'pyyaml','huggingface_hub':'huggingface-hub','safetensors':'safetensors','imageio_ffmpeg':'imageio-ffmpeg','serial':'pyserial','typing_extensions':'typing-extensions','deepdiff':'deepdiff','git':'gitpython','tree':'dm-tree'}

def sha(b): return hashlib.sha256(b).hexdigest()
def dump(name, obj): (OUT/name).write_text(json.dumps(obj, indent=2, sort_keys=True)+'\n', encoding='utf8')
def imports(raw, module, is_package):
    tree=ast.parse(raw); edges=[]; dynamic=[]
    package=module if is_package else module.rpartition('.')[0]
    def visit(node, deferred=False, conditional=False):
        if isinstance(node,ast.If) and ast.unparse(node.test) in ('TYPE_CHECKING','typing.TYPE_CHECKING'):
            dynamic.append(dict(line=node.lineno,call='TYPE_CHECKING-only body excluded at runtime',deferred=True,conditional=True))
            for child in node.body: visit(child,True,True)
            for child in node.orelse: visit(child,deferred,conditional)
            return
        if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef,ast.Lambda)): deferred=True
        if isinstance(node,(ast.If,ast.Try,ast.TryStar,ast.Match)): conditional=True
        if isinstance(node,ast.Import):
            for a in node.names: edges.append((a.name,node.lineno,deferred,conditional))
        elif isinstance(node,ast.ImportFrom):
            base=node.module or ''
            if node.level:
                parts=package.split('.')
                base='.'.join(parts[:len(parts)-node.level+1]+([base] if base else []))
            if base: edges.append((base,node.lineno,deferred,conditional))
            for a in node.names:
                if a.name!='*': edges.append((base+'.'+a.name,node.lineno,deferred,conditional))
        elif isinstance(node,ast.Call):
            name=ast.unparse(node.func)
            if name.endswith(('import_module','__import__','from_pretrained','find_spec','entry_points')):
                dynamic.append(dict(line=node.lineno,call=ast.unparse(node)[:300],deferred=deferred,conditional=conditional))
        for child in ast.iter_child_nodes(node): visit(child,deferred,conditional)
    visit(tree)
    return edges,dynamic

def local_source(module, wheel_sources):
    if module in wheel_sources: return wheel_sources[module]
    parts=module.split('.')
    if parts[0]=='portable_unit': base=ROOT/'research/pusht_formal_act_20261024'
    elif parts[0]=='research': base=ROOT
    else: return None
    p=base.joinpath(*parts)
    for path,package in ((p.with_suffix('.py'),False),(p/'__init__.py',True)):
        if path.is_file(): return (path.read_bytes(),package,str(path.relative_to(ROOT)))
    return None

def graph(seeds,sources):
    queue=list(seeds); seen={}; edges=[]; deferred=[]; dynamic=[]; external={}
    while queue:
        name=queue.pop(0)
        if name in seen: continue
        source=local_source(name,sources)
        if source is None: continue
        raw,pkg,path=source; seen[name]=dict(path=path,sha256=sha(raw),bytes=len(raw))
        for i in range(1,len(name.split('.'))):
            parent='.'.join(name.split('.')[:i])
            if local_source(parent,sources): queue.append(parent)
        found,dyn=imports(raw,name,pkg)
        dynamic.extend(dict(module=name,**d) for d in dyn)
        for target,line,later,conditional in found:
            row=dict(source=name,target=target,line=line,conditional=conditional)
            if later: deferred.append(row); continue
            edges.append(row)
            if local_source(target,sources): queue.append(target)
            elif target.split('.')[0] not in ('lerobot','research','portable_unit','__future__') and target.split('.')[0] not in sys.stdlib_module_names:
                external.setdefault(target.split('.')[0],[]).append(row)
    return dict(modules=seen,edges=edges,deferred_imports=deferred,dynamic_calls=dynamic,external=external)

def verified_cache():
    manifest=json.loads((OLD/'SOURCE_SHA256.json').read_text())
    commands=[json.loads(s) for s in (OLD/'COMMANDS.jsonl').read_text().splitlines()]
    result={}; receipts=[]; rejected=[]
    for r in manifest['metadata_files']:
        p=ROOT/r['path']; raw=p.read_bytes()
        assert sha(raw)==r['sha256'] and len(raw)==r['bytes'], str(p)
        ok=any(c['returncode']==0 and str(p) in c['command'] for c in commands)
        if p.name=='metadata_datasets_4.0.0.json':
            original=json.loads((OLD/'attempt001/DELIVERY_SHA256.json').read_text())
            ok=any(x['path']==r['path'] and x['sha256']==sha(raw) for x in original['files'])
        if not ok: rejected.append(r); continue
        data=json.loads(raw)
        if data.get('info',{}).get('version') and 'urls' in data:
            key=(canonicalize_name(data['info']['name']),data['info']['version'])
            result[key]=(data,r)
        receipts.append(r)
    return result,receipts,rejected

def main():
    assert sys.flags.isolated and sys.dont_write_bytecode
    assert shutil.disk_usage(ROOT).free>=3*1024**3+10*1024**2
    OUT.mkdir(parents=True,exist_ok=True)
    raw=WHEEL.read_bytes(); assert sha(raw)==EXPECTED
    sources={}
    with zipfile.ZipFile(WHEEL) as z:
        requirements=email.message_from_bytes(z.read('lerobot-0.4.4.dist-info/METADATA')).get_all('Requires-Dist')
        for n in z.namelist():
            if n.startswith('lerobot/') and n.endswith('.py'):
                module=n[:-3].replace('/','.'); pkg=module.endswith('.__init__')
                if pkg: module=module[:-9]
                sources[module]=(z.read(n),pkg,'wheel!'+n)
        expanded=sum(i.file_size for i in z.infolist())
    seeds=['lerobot.policies.smolvla.configuration_smolvla','lerobot.policies.smolvla.processor_smolvla','lerobot.policies.smolvla.modeling_smolvla','lerobot.configs.types','research.b1_second_task_20261028.smol_adapter041.adapter']
    g=graph(seeds,sources); dump('LOCAL_GRAPH.json',g)
    cache,receipts,rejected=verified_cache()
    old=json.loads((OLD/'RESOLUTION.json').read_text())['packages']
    required={ALIASES.get(n,canonicalize_name(n)) for n in g['external']}
    required.update(('torch','torchvision','pyarrow','numpy','transformers','tokenizers','huggingface-hub','safetensors'))
    # Do not start from LeRobot distribution extras or all64 previous records.
    constraints={}; reasons={n:['probe assertion or eager local graph'] for n in required}
    for text in requirements:
        r=Requirement(text); n=canonicalize_name(r.name)
        if n in required and (not r.marker or any(r.marker.evaluate({'extra':e}) for e in ('','smolvla','transformers-dep'))): constraints.setdefault(n,[]).append(str(r.specifier))
    queue=sorted(required); selected={}; unresolved=[]; conflicts=[]; identities=[]
    while queue:
        n=queue.pop(0)
        if n in selected: continue
        rec=old.get(n)
        if not rec:
            try:
                d=md.distribution(n); p=Path(d._path)/'METADATA'
                rec=dict(name=n,version=d.version,source='readonly-host',requires=d.requires or [],metadata_path=str(p),metadata_sha256=sha(p.read_bytes()))
            except md.PackageNotFoundError: pass
        if not rec: unresolved.append(dict(name=n,reason='No selected-version source/metadata in verified047 cache')); continue
        rec=dict(rec)
        if rec['source']=='official-pypi-wheel':
            entry=cache.get((n,rec['version']))
            if not entry: unresolved.append(dict(name=n,reason='No valid successful metadata cache')); continue
            data,receipt=entry
            match=[f for f in data['urls'] if f['filename']==rec['filename'] and f['size']==rec['size'] and f['digests']['sha256']==rec['sha256'] and not f.get('yanked')]
            assert len(match)==1,n
            rec['metadata_evidence']=receipt
            assert rec['requires']==(data['info']['requires_dist'] or [])
        elif rec['source']=='readonly-host':
            p=Path(rec['metadata_path']); b=p.read_bytes(); assert sha(b)==rec['metadata_sha256'],n
            identities.append(dict(path=str(p),sha256=sha(b),bytes=len(b)))
        else: raise AssertionError(rec)
        selected[n]=rec
        for text in rec['requires']:
            r=Requirement(text)
            if r.marker and not r.marker.evaluate({'extra':''}): continue
            child=canonicalize_name(r.name)
            constraints.setdefault(child,[]).append(str(r.specifier))
            reasons.setdefault(child,[]).append(n+': '+text)
            if child not in queue and child not in selected: queue.append(child)
    for n,reqs in constraints.items():
        if n in selected and any(not Requirement(n+s).specifier.contains(selected[n]['version']) for s in reqs): conflicts.append(dict(name=n,version=selected[n]['version'],constraints=reqs))
    selected_wheels=[v for v in selected.values() if v['source']=='official-pypi-wheel']
    for n,rec in selected.items():
        try: current=md.version(n)
        except md.PackageNotFoundError: current=None
        rec['current_isolated_host_version']=current
        rec['diagnostic']='MISSING' if current is None else ('REPLACEMENT_CANDIDATE' if current!=rec['version'] else 'METADATA_MATCH_ONLY_NOT_IMPORT_VERIFIED')
    size=sum(v['size'] for v in selected_wheels)
    excluded=[]
    for text in requirements:
        r=Requirement(text); n=canonicalize_name(r.name)
        if r.marker and not any(r.marker.evaluate({'extra':e}) for e in ('','smolvla','transformers-dep')): continue
        if n not in selected:
            excluded.append(dict(name=n,requirement=text,status='NOT_IN_LOCAL_EAGER_OR_SELECTED_METADATA_GRAPH; NOT_GLOBAL_EXCLUSION_PROOF'))
    mandatory_names={'torchvision','pyarrow','transformers','datasets','huggingface-hub','tokenizers'}
    mandatory=[v for n,v in selected.items() if n in mandatory_names and v['source']=='official-pypi-wheel']
    lower=sum(v['size'] for v in mandatory)*2+expanded
    unknowns=['Dependency extras are not recursively expanded by this bounded generator: datasets requires fsspec[http]; aiohttp is independently selected via datasets, but extras closure is not certified.',
      'Selected third-party source ZIPs are not cached: import-time side effects and lazy module closure cannot be exhaustively inspected from requires_dist.',
      'transformers4.57.6 AutoProcessor/AutoTokenizer/SmolVLMForConditionalGeneration lazy attribute resolution; model-module imports can load image/audio/video helpers even without a model instance.',
      'Optional packages already installed in host may activate additional conditional paths; metadata presence is not ABI/import acceptance.',
      'Local deferred calls, decorators, class creation and import_utils availability checks are not a whole-program execution proof. Deferred import list retained for review.',
      'Wheel expanded sizes are UNKNOWN except the existing LeRobot ZIP. No compression ratio assumed.',
      'No pip-check/full LeRobot distribution consistency: omitted declared dependencies would violate full requires_dist environment even if probe eventually passes.']
    result=dict(status='UNKNOWN_NOT_INSTALL_ADMITTED',seeds=seeds,initial_import_distributions=sorted(required),packages=selected,constraints=constraints,reasons=reasons,unresolved=unresolved,conflicts=conflicts,omitted_lerobot_requirements=excluded,unknowns=unknowns,
      budget=dict(original_remaining=491973111,known_candidate_wheel_bytes=size,known_candidate_network_plus_retained_wheel_bytes=2*size,mandatory_selected_artifact_floor_bytes=lower,expanded_lerobot_bytes=expanded,expanded_new_wheels_bytes=None,total_upper_bound_bytes=None,feasibility='UNKNOWN',floor_scope='Fixed selected versions with retained verified wheels and LeRobot extraction; excludes unknown deps/expansion/048 bytes'),
      wheel=dict(path=str(WHEEL.relative_to(ROOT)),sha256=EXPECTED,bytes=len(raw),expanded_bytes=expanded),cache_successful=receipts,cache_rejected_partials=rejected,host_metadata=identities,
      historical047_request_constraint='FAIL: two URLs four requests each; subsequent three offline tests do not erase history',native_acceptance='NOT_RUN')
    dump('DIAGNOSIS.json',result)
    lines=['# CANDIDATE ONLY: incomplete dynamic closure, do not install; no installer is invoked.', '# Existing LeRobot patched wheel SHA256 '+EXPECTED]
    lines += [v['name']+'=='+v['version']+' --hash=sha256:'+v['sha256'] for v in sorted(selected_wheels,key=lambda v:v['name'])]
    (OUT/'CANDIDATE_INSTALL.txt').write_text('\n'.join(lines)+'\n',encoding='utf8')
    inputs=[OLD/'SOURCE_SHA256.json',OLD/'RESOLUTION.json',OLD/'COMMANDS.jsonl',OLD/'BUDGET.json',ROOT/'research/b1_second_task_20261028/smol_cpu047/probe.py']
    tokenizer=ROOT/'.runtime/smolvla_portable_processor_r1_20261021/fresh_a_d4ed1f02a0694988a9c1d18be97f5ba0/vlm/7b375e1b73b11138ff12fe22c8f2822d8fe03467'
    for name in ('tokenizer_config.json','tokenizer.json','special_tokens_map.json','vocab.json','merges.txt'):
        if (tokenizer/name).is_file(): inputs.append(tokenizer/name)
    dump('INPUT_SHA256.json',[dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=sha(p.read_bytes())) for p in inputs])
    print(json.dumps(dict(status=result['status'],local_modules=len(g['modules']),external=sorted(g['external']),packages=len(selected),unresolved=unresolved,conflicts=conflicts,known_wheel_bytes=size,mandatory_retained_floor=lower,omitted=[x['name'] for x in excluded]),indent=2))

if __name__=='__main__': main()
