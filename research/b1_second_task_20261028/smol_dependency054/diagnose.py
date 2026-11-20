"""Read-only source diagnosis; outputs only this task's reports. No target imports."""
from pathlib import Path
import collections, hashlib, importlib.util, importlib.metadata as md, json, shutil, sys, zipfile
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT/'reports/b1_second_task_20261028/smol_dependency054'
OLD = ROOT/'reports/b1_second_task_20261028/smol_import048'
def sha(b): return hashlib.sha256(b).hexdigest()
def read(p): return json.loads(p.read_text(encoding='utf8'))
def dump(n,o): (OUT/n).write_text(json.dumps(o,ensure_ascii=False,indent=2)+'\n',encoding='utf8')

def main():
    assert sys.flags.isolated and sys.dont_write_bytecode
    assert shutil.disk_usage(ROOT).free > 3*1024**3+36450000+2*1024**2
    OUT.mkdir(parents=True,exist_ok=True)
    spec=importlib.util.spec_from_file_location('existing048',ROOT/'research/b1_second_task_20261028/smol_import048/analyze.py')
    a=importlib.util.module_from_spec(spec); spec.loader.exec_module(a)
    cache,receipts,rejected=a.verified_cache() # Original SHA+successful-receipt validation; rejects failed partials.
    d=read(OLD/'DIAGNOSIS.json'); g=read(OLD/'LOCAL_GRAPH.json')
    ledger=read(ROOT/'reports/b1_second_task_20261028/smol_cpu053/ZIP_LEDGER.json')
    inputs=[]; sources={}; zips={}; wheel_rows=[]
    paths=[(a.WHEEL,a.EXPECTED,None)]+[(ROOT/x['path'],x['sha256'],x) for x in ledger['verified']]
    for p,expected,rec in paths:
        b=p.read_bytes(); assert sha(b)==expected
        with zipfile.ZipFile(p) as z:
            expanded=sum(i.file_size for i in z.infolist())
            if rec: assert len(b)==rec['bytes'] and expanded==rec['zip_expanded_bytes']
            wheel_rows.append(dict(path=str(p.relative_to(ROOT)),sha256=expected,bytes=len(b),expanded_bytes=expanded))
            prefix=p.name.split('-')[0]; zips[prefix]={}
            for n in z.namelist():
                if n.endswith(('.py','METADATA')):
                    raw=z.read(n); zips[prefix][n]=raw
                    if prefix in ('lerobot','datasets','draccus') and n.endswith('.py'):
                        mod=n[:-3].replace('/','.'); pkg=mod.endswith('.__init__')
                        if pkg: mod=mod[:-9]
                        sources[mod]=(raw,pkg,str(p.relative_to(ROOT))+'!'+n)
    for mod,rec in g['modules'].items():
        src=a.local_source(mod,sources); assert src and sha(src[0])==rec['sha256'],mod
    # Reuse the exact048 graph implementation; now datasets/draccus sources are real.
    ng=a.graph(d['seeds'],sources)
    dump('SOURCE_GRAPH.json',ng)
    q=collections.deque((s,[]) for s in d['seeds']); chains={}
    while q:
        n,chain=q.popleft()
        if n in chains: continue
        chains[n]=chain
        for i in range(1,len(n.split('.'))):
            parent='.'.join(n.split('.')[:i])
            if parent in ng['modules']: q.append((parent,chain+[dict(source=n,line='Python parent __init__',target=parent)]))
        for e in ng['edges']:
            if e['source']==n and not e['conditional'] and e['target'] in ng['modules']: q.append((e['target'],chain+[e]))
    aliases={'pyserial':'serial','pyyaml-include':'yamlinclude','typing-inspect':'typing_inspect','huggingface-hub':'huggingface_hub'}
    evidence=[]
    def excerpt(prefix,name,start,end):
        raw=zips[prefix][name]; lines=raw.decode('utf8').splitlines()
        row=dict(wheel=prefix,member=name,member_sha256=sha(raw),start=start,end=min(end,len(lines)),lines=[f'{i}: {lines[i-1]}' for i in range(start,min(end,len(lines))+1)])
        evidence.append(row); return prefix+'!'+name+':'+str(start)
    # Actual package initializers and selected lazy path, rather than metadata alone.
    for pre,n,s,e in [('draccus','draccus/__init__.py',1,14),('draccus','draccus/options.py',1,14),('draccus','draccus/parsers/config_parsers.py',1,65),('draccus','draccus/parsers/yaml_loader.py',1,8),('draccus','draccus/parsers/yaml_loader.py',78,81),('datasets','datasets/__init__.py',15,47),('datasets','datasets/arrow_dataset.py',50,80),('transformers','transformers/models/smolvlm/modeling_smolvlm.py',20,65),('transformers','transformers/processing_utils.py',25,100),('transformers','transformers/audio_utils.py',20,60),('transformers','transformers/models/auto/tokenization_auto.py',1080,1160),('transformers','transformers/tokenization_utils_fast.py',20,40),('transformers','transformers/dependency_versions_check.py',15,65)]:
        excerpt(pre,n,s,e)
    # Requested-extra metadata closure, starting at048's actual selected distributions.
    pk=dict(d['packages']); requested={n:{''} for n in pk}; extra_edges=[]; missing=[]; done=set(); extra_host=[]; active_requirements=[]
    while True:
        pending=[(n,e) for n,es in requested.items() for e in es if (n,e) not in done]
        if not pending: break
        for n,e in pending:
            done.add((n,e))
            if n not in pk:
                try:
                    hd=md.distribution(n); hp=Path(hd._path)/'METADATA'; hb=hp.read_bytes()
                    pk[n]=dict(name=n,version=hd.version,requires=hd.requires or [],source='readonly-host',metadata_path=str(hp),metadata_sha256=sha(hb))
                    extra_host.append(dict(pk[n]))
                except (md.PackageNotFoundError,FileNotFoundError):missing.append(dict(name=n,extra=e));continue
            for req in pk[n]['requires']:
                r=Requirement(req)
                if r.marker and not r.marker.evaluate({'extra':e}):continue
                child=canonicalize_name(r.name)
                active_requirements.append(dict(parent=n,extra=e,requirement=req,child=child))
                if e or r.extras:extra_edges.append(dict(parent=n,parent_extra=e,requirement=req,child=child))
                requested.setdefault(child,{''}).update(r.extras)
    closure_conflicts=[dict(x,selected_version=pk[x['child']]['version']) for x in active_requirements if x['child'] in pk and not Requirement(x['requirement']).specifier.contains(pk[x['child']]['version'])]
    rows=[]
    for x in ledger['missing_candidates']:
        n=x['name']; p=pk[n]; entry,receipt=cache[(n,p['version'])]
        assert any(f['filename']==x['filename'] and f['size']==x['size'] and f['digests']['sha256']==x['sha256'] and not f.get('yanked') for f in entry['urls'])
        ext=aliases.get(n,n.replace('-','_'))
        direct=[e for e in ng['external'].get(ext,[]) if not e['conditional'] and e['source'] in chains]
        row=dict(x,selected_version=p['version'],constraints=d['constraints'].get(n,[]),metadata_evidence=receipt,
                 status='REQUIRED_IMPORT' if direct else 'UNKNOWN_IMPORT_REQUIRED_METADATA',exclude=False,
                 source_evidence=[dict(edge=e,unconditional_path=chains[e['source']],source=ng['modules'][e['source']]) for e in direct],
                 metadata_reasons=d['reasons'].get(n,[]))
        if n in ('torchvision','pyarrow'):
            row.update(status='REQUIRED_EXPLICIT_PROBE',probe='research/b1_second_task_20261028/smol_cpu047/probe.py:28-32')
        if n=='tokenizers':
            row.update(status='REQUIRED_CURRENT_HOST_RUNTIME_CHECK',evidence='transformers!transformers/dependency_versions_check.py:26-59 checks tokenizers when installed; current host0.13.2 violates selected4.57.6 requirement>=0.22.0,<=0.23.0. Host removal is not authorized; original AutoTokenizer use_fast defaults true.')
        if n=='orderly-set':row['uncertainty']='deepdiff8.6.1 source is unavailable; unconditional requires_dist proves distribution requirement, not actual import timing. Cannot exclude.'
        if n=='pyyaml-include':
            row.update(status='CONDITIONAL_YAML_PATH_UNKNOWN_EXCLUSION',evidence='draccus!draccus/parsers/config_parsers.py:31-46 imports yaml_loader only inside parse_string/load_config; yaml_loader.py:3 imports yamlinclude. Not eager merely because Options references YAMLParser. Selected third-party deferred/dynamic execution not completely resolved; no global exclusion.')
        try:
            dist=md.distribution(n); mp=Path(dist._path)/'METADATA'
            if not mp.is_file(): mp=Path(dist._path)/'PKG-INFO'
            mb=mp.read_bytes()
            row['current_host']=dict(version=dist.version,metadata_path=str(mp),sha256=sha(mb),constraints_match=all(Requirement(n+s).specifier.contains(dist.version) for s in row['constraints']))
        except md.PackageNotFoundError: row['current_host']=None
        rows.append(row)
    for n,p in pk.items():
        if p['source']=='readonly-host':assert sha(Path(p['metadata_path']).read_bytes())==p['metadata_sha256']
    dump('SOURCE_EXCERPTS.json',evidence)
    dump('SELECTION.json',dict(status='BLOCKED_NO_SAFE_EXCLUSIONS',installation_admitted=False,native_probe='NOT_RUN',rows=rows,
      requested_extras={n:sorted(es) for n,es in requested.items() if len(es)>1},extra_edges=extra_edges,missing_extra_metadata=missing,additional_readonly_host_metadata=extra_host,closure_conflicts=closure_conflicts,
      excluded_17=[],verified_wheels=wheel_rows,known_missing_wheel_bytes=sum(x['size'] for x in rows),
      budget=dict(inherited_remaining_bytes=350274925,known_additional_payload_plus_retained_missing_wheels=2*sum(x['size'] for x in rows),known_expansion_five_plus_lerobot=sum(x['expanded_bytes'] for x in wheel_rows),total_upper_bound=None),
      limits=['This is import closure evidence, not full LeRobot distribution requirements compliance.','No proof of all third-party dynamic/lazy paths or optional-installed ABI compatibility.','Missing17 ZIP expansion and installer staging/temporary-space bounds are unknown.','No downloads or installations; no original acceptance rerun; full training extras not globally excluded.']))
    for p in [OLD/'DIAGNOSIS.json',OLD/'LOCAL_GRAPH.json',ROOT/'research/b1_second_task_20261028/smol_import048/analyze.py',ROOT/'research/b1_second_task_20261028/smol_cpu047/probe.py',ROOT/'reports/b1_second_task_20261028/smol_cpu053/ZIP_LEDGER.json',ROOT/'reports/b1_second_task_20261028/smol_cpu053/BUDGET.json',ROOT/'reports/b1_second_task_20261028/smol_cpu050/LAZY_INSPECTION.json']:
        b=p.read_bytes();inputs.append(dict(path=str(p.relative_to(ROOT)),bytes=len(b),sha256=sha(b)))
    dump('INPUT_SHA256.json',dict(inputs=inputs,verified_successful_metadata=receipts,rejected_failed_partials=rejected))
    print(json.dumps(dict(status='BLOCKED_NO_SAFE_EXCLUSIONS',classification=collections.Counter(x['status'] for x in rows),extras_missing=missing,closure_conflicts=closure_conflicts,requested_extras={n:sorted(es) for n,es in requested.items() if len(es)>1},known_missing_bytes=sum(x['size'] for x in rows),graph_modules=len(ng['modules'])),indent=2))

if __name__=='__main__':main()
