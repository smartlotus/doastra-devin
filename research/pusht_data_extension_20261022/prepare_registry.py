"""Reserve a fixed new cohort against known indexed history; never launch collection."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[2]
PLAN=ROOT/'plans/pusht_data_extension_20261022'
REPORT=ROOT/'reports/pusht_data_extension_20261022'
ROOTS=list(range(2036205000,2036205032))


def run():
    PLAN.mkdir(exist_ok=True);REPORT.mkdir(exist_ok=True)
    excludes=['!**/.git/**','!**/venv/**','!**/.venv/**','!**/site-packages/**',
        '!**/node_modules/**','!**/wheels/**','!**/__pycache__/**','!**/private/**',
        '!**/.private/**','!**/lerobot/**','!**/doastra/**',
        '!research/pusht_data_extension_20261022/**',
        '!plans/pusht_data_extension_20261022/**','!reports/pusht_data_extension_20261022/**']
    base=['rg','--hidden','--no-ignore']
    for value in excludes:base.extend(['-g',value])
    pattern=r'(^|[^0-9])20362050(0[0-9]|[12][0-9]|3[01])([^0-9]|$)'
    # Directory/dependency pruning applies to both path and metadata searches.
    listed=subprocess.run([*base,'--files','.'],cwd=ROOT,capture_output=True,timeout=45,check=True)
    paths=listed.stdout.decode('utf8').splitlines()
    import re
    path_hits=[p for p in paths if re.search(pattern,p)]
    metadata=['*.json','*.jsonl','*.csv','*.md','*.txt','*.yaml','*.yml','*.toml','*.py','*.ps1','*.bat','*.sh','*.log']
    # rg's last matching glob wins. Append exclusions after the positive file
    # extensions so dependencies, credentials and this new proposal stay out.
    query=['rg','--hidden','--no-ignore','-l']
    for extension in metadata:query.extend(['-g',extension])
    for exclusion in excludes:query.extend(['-g',exclusion])
    query.extend([pattern,'.'])
    searched=subprocess.run(query,cwd=ROOT,capture_output=True,timeout=45)
    backend='rg'
    if searched.returncode not in (0,1):
        (REPORT/'ROOT_DEDUP_INCOMPLETE.json').write_text(json.dumps(dict(
            status='INCOMPLETE_NO_ROOTS_RESERVED',returncode=searched.returncode,
            stderr=searched.stderr.decode('utf8',errors='replace'),
            candidate_metadata_files=searched.stdout.decode('utf8',errors='replace').splitlines(),
            observed_at_utc=datetime.now(timezone.utc).isoformat()),indent=2)+'\n',encoding='utf8')
        # A second rg process can fail to initialize on this Windows host.
        # Reuse the already enumerated, pruned file index with a bounded-memory
        # in-process stream search; never change credential ACLs to scan them.
        import codecs,time
        backend='python_stream_fallback_after_rg_error'
        suffixes={value[1:] for value in metadata};hits=[];read_errors=[]
        started=time.monotonic()
        for relative in paths:
            path=ROOT/relative
            if path.suffix.lower() not in suffixes:continue
            if time.monotonic()-started>45:
                raise RuntimeError('Full indexed metadata fallback exceeded45seconds; no roots reserved')
            if any(part in ('private','.private') for part in path.parts):
                raise RuntimeError('Pruned index unexpectedly includes credential storage')
            try:
                with path.open('rb') as stream:
                    start=stream.read(4);stream.seek(0)
                    encoding=('utf-32' if start.startswith((b'\xff\xfe\x00\x00',b'\x00\x00\xfe\xff'))
                              else 'utf-16' if start.startswith((b'\xff\xfe',b'\xfe\xff')) else 'utf-8-sig')
                    decode=codecs.getincrementaldecoder(encoding)(errors='replace');tail=''
                    while True:
                        block=stream.read(1024*1024)
                        text=tail+decode.decode(block,final=not block)
                        if re.search(pattern,text):hits.append(relative);break
                        if not block:break
                        tail=text[-64:]
            except (OSError,ValueError) as exc:read_errors.append(dict(path=relative,error_type=type(exc).__name__))
        if read_errors:
            (REPORT/'STREAM_READ_ERRORS.json').write_text(json.dumps(read_errors,indent=2)+'\n',encoding='utf8')
            raise RuntimeError('Some indexed history remains unreadable; no roots reserved')
    else:
        hits=searched.stdout.decode('utf8').splitlines()
    if path_hits or hits:raise ValueError('Proposed roots already occur in indexed history; no automatic seed substitution')
    if len(ROOTS)!=32 or len(set(ROOTS))!=32:raise ValueError('Invalid fixed cohort')
    reserved=set(range(2036102000,2036102128))|set(range(2036103000,2036103128))
    reserved|=set(range(2036103200,2036103248))|set(range(2036104000,2036104032))|{2036102999}
    if set(ROOTS)&reserved:raise ValueError('Root overlaps old/UNKNOWN/holdout/closed cohort')
    units=[dict(ordinal=160+i,root=seed,condition='home' if i%2==0 else 'target_x_p030',
                delta=[0.,0.] if i%2==0 else [.03,0.],status='PROPOSED_NOT_OPENED')
           for i,seed in enumerate(ROOTS)]
    scan=dict(status='NO_COLLISION_IN_KNOWN_INDEXED_HISTORY',observed_at_utc=datetime.now(timezone.utc).isoformat(),
        root_ids=ROOTS,path_count=len(paths),path_index_sha256=sha256(listed.stdout).hexdigest(),
        candidate_path_hits=path_hits,candidate_metadata_hits=hits,metadata_search_exit=searched.returncode,
        metadata_search_backend=backend,
        exclusions=excludes,metadata_extensions=metadata,maximum_indexed_file_bytes=None,
        complete_known_old_ranges_explicitly_reserved=True,known_UNKNOWN_roots=[2036102112,2036103112],
        late_exposure_UNKNOWN_range=[2036103113,2036103127],
        limits='Indexed local history/source/filenames, plus explicitly reserved old/UNKNOWN/holdout ranges. '
               'Not a claim that arbitrary unindexed provider history was observed. Large raw arrays and credentials are not searched.',
        native_calls=0,VM_requests=0,training_calls=0)
    registry=dict(schema='pusht.fixed-cohort-proposal.v1',status='PROPOSAL_REQUIRES_R0_EVIDENCE_REVIEW',
        cloud_collection_authorized=False,owner_thread='01a1425a-d16e-7612-a366-4d9ce6d6d060',
        cohort_size=32,home_count=16,shift_count=16,units=units,
        historical_160_dispositions=dict(qualified=99,LABEL_FAIL=8,RESOURCE_CENSORED=5,UNKNOWN=1,NOT_RUN=47),
        old_closed_or_UNKNOWN_units_replayed=False,new_total_registered_if_approved=192,
        early_stop_after_48=False,selection='After all32 dispositions, first48 QUALIFIED per condition in registered order; first12 each form base24',
        thresholds_unchanged=dict(position_m=.015,yaw_deg=5,extra_controls=10,numeric_replay=True),
        source_and_T1_qualification='Required on actual new CPU VM before any proposed root is OPENED',
        root_deconfliction_receipt_canonical_sha256=sha256(json.dumps(scan,sort_keys=True).encode()).hexdigest())
    (REPORT/'ROOT_DEDUP_SCAN.json').write_text(json.dumps(scan,indent=2)+'\n',encoding='utf8')
    registry['root_deconfliction_receipt_sha256']=sha256((REPORT/'ROOT_DEDUP_SCAN.json').read_bytes()).hexdigest()
    (PLAN/'REGISTRY_PROPOSAL.json').write_text(json.dumps(registry,indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(status=scan['status'],indexed_paths=len(paths),proposed_roots=len(ROOTS),
          native_calls=0,VM_requests=0,cloud_collection_authorized=False)))


if __name__=='__main__':run()
