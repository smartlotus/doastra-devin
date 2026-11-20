"""Close failed bounded phase; never installs or retries."""
import importlib.util,json,shutil,zipfile
from pathlib import Path
p=Path(__file__).with_name('download.py');spec=importlib.util.spec_from_file_location('bounded',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
d=json.loads((m.OUT/'DOWNLOAD.json').read_text())
assert d['status']=='STOPPED_FIRST_FAILURE' and [r['name'] for r in d['attempts']]==['av','datasets']
assert d['attempts'][0]['verified'] and not d['attempts'][1]['verified']
assert d['network_charge_bytes']==15905556 and d['elapsed_seconds']<300
m.verify_manifest(m.OLD/'DELIVERY_SHA256.json');m.verify_manifest(m.OLD/'RUNTIME_SHA256.json')
m.verify_manifest(m.ROOT/'reports/b1_second_task_20261028/smol_import048/DELIVERY_SHA256.json')
zips=[]
for r in d['verified']:
    p=m.ROOT/r['path'];assert p.stat().st_size==r['bytes'] and m.sha(p)==r['sha256']
    with zipfile.ZipFile(p) as z:
        infos=z.infolist();expanded=sum(i.file_size for i in infos)
        assert expanded==r['zip_expanded_bytes']
        assert all(not i.filename.startswith(('/', '\\')) and '..' not in Path(i.filename).parts for i in infos)
        zips.append(dict(**r,expanded_cluster_estimate=sum(((i.file_size+4095)//4096)*4096 for i in infos)))
m.dump('ZIP_LEDGER.json',dict(verified=zips,known_expanded_bytes=sum(r['zip_expanded_bytes'] for r in zips),all_candidate_expanded_bytes=None,installation_temporary_bound_bytes=None,installation_attempts=0,installation_bytes=0,missing_candidate_count=19,missing_candidate_full_bytes=39090439,closure_status='UNKNOWN: remaining wheels unavailable; requested extras and availability-dependent lazy imports not validated'))
tests=json.loads((m.OUT/'OFFLINE_TEST.json').read_text());assert len(tests['rejected'])==5
m.dump('VERIFICATION.json',dict(old050_all_delivery_and_runtime_hashes='PASS_UNCHANGED',old048_delivery_hashes='PASS_UNCHANGED',new_whole_av_sha='PASS',new_av_strict206='PASS',offline_negative_cases=tests['rejected'],requests_per_artifact='PASS_ONE_EACH',first_failure_stop='PASS',raw_stderr_capture='PASS_BYTES_RETAINED_SAFE_DECODE',historical047_four_requests='FAIL_PRESERVED',historical050_decode_defect='PRESERVED',native_probe='NOT_RUN',config_processor_policy='NOT_RUN',torchvision_native_ops='NOT_RUN',pyarrow='NOT_RUN'))
m.dump('RUNTIME_SHA256.json',dict(files=[dict(path=p.relative_to(m.ROOT).as_posix(),bytes=p.stat().st_size,sha256=m.sha(p)) for p in sorted(m.RUN.rglob('*')) if p.is_file()]))
for _ in range(5):
    files=[p for base in (m.CODE,m.OUT,m.RUN) for p in base.rglob('*') if p.is_file()]
    logical=sum(p.stat().st_size for p in files);rounded=m.disk()
    budget=dict(original_limit_bytes=536870912,inherited_remaining_bytes=418660958,inherited_charge_bytes=118209954,new_network_charged_upper_bytes=d['network_charge_bytes'],new_payload_reported_bytes=sum(int(a['stdout']) for a in d['attempts']),new_disk_logical_bytes=logical,new_disk_cluster_rounded_estimate_bytes=rounded,remaining_conservative_bytes=418660958-d['network_charge_bytes']-rounded,new_network_cap_bytes=m.CAP,new_network_cap_unused_bytes=m.CAP-d['network_charge_bytes'],phase_closed=True,download_phase_elapsed_seconds=d['elapsed_seconds'],root_reserve_bytes=m.RESERVE,disk_floor_bytes=m.FLOOR,observed_free_bytes=shutil.disk_usage('C:/').free,installation_bytes=0,installation_attempts=0,complete_zip_expansion_bytes=None,install_temporary_bound_bytes=None,note='Includes all051 code/reports/rawlogs/offline fixtures/suffix/full combination/failed partial. Previous050 costs retained. Failure charged expected full494825+1, not actual31579. Network payload charge excludes unmeasured protocol overhead; cluster rounding is estimate not measured allocation. No evidence deleted.')
    assert budget['remaining_conservative_bytes']>0 and budget['observed_free_bytes']>=m.FLOOR+m.RESERVE
    m.dump('BUDGET.json',budget)
    m.dump('DELIVERY_SHA256.json',dict(files=[dict(path=p.relative_to(m.ROOT).as_posix(),bytes=p.stat().st_size,sha256=m.sha(p)) for base in (m.CODE,m.OUT) for p in sorted(base.rglob('*')) if p.is_file() and p.name!='DELIVERY_SHA256.json'],excluded=['.runtime/smol_cpu051 all wheel/suffix/partial/offline fixture files (locally retained)', 'all050 original files, wheels and environment sources', 'all environments and credentials']))
assert m.disk()==budget['new_disk_cluster_rounded_estimate_bytes']
assert sum(p.stat().st_size for base in (m.CODE,m.OUT,m.RUN) for p in base.rglob('*') if p.is_file())==budget['new_disk_logical_bytes']
print(json.dumps(budget,indent=2))
