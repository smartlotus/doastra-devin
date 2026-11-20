"""Offline closeout only; preserve failures, prior files, and original budget."""
import importlib.util,json,shutil,zipfile
from pathlib import Path
p=Path(__file__).with_name('download.py');s=importlib.util.spec_from_file_location('stage',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
d=json.loads((m.OUT/'DOWNLOAD.json').read_text())
assert d['phase_closed'] and d['failures']==3 and d['reason']=="AssertionError('THREE_FAILURES')"
assert d['elapsed_seconds']<=300 and d['network_charge_bytes']<=m.CAP
assert len({a['name'] for a in d['attempts']})==len(d['attempts'])==5
assert [a['name'] for a in d['attempts'] if a['verified']]==['datasets','draccus']
for name in ('smol_import048','smol_cpu050','smol_cpu051'):
    old=m.ROOT/'reports/b1_second_task_20261028'/name
    m.m.verify_manifest(old/'DELIVERY_SHA256.json')
    if (old/'RUNTIME_SHA256.json').exists(): m.m.verify_manifest(old/'RUNTIME_SHA256.json')
zips=[]
for r in d['verified']:
    p=m.ROOT/r['path'];assert p.stat().st_size==r['bytes'] and m.m.sha(p)==r['sha256']
    with zipfile.ZipFile(p) as z:
        infos=z.infolist();expanded=sum(i.file_size for i in infos);assert expanded==r['zip_expanded_bytes']
        zips.append(dict(**r,expanded_cluster_estimate=sum(((i.file_size+4095)//4096)*4096 for i in infos)))
got={Path(r['path']).name for r in zips}
missing=[r for r in d['candidates'] if r['filename'] not in got]
assert len(missing)==17
m.dump('ZIP_LEDGER.json',dict(verified=zips,known_expanded_bytes=sum(r['zip_expanded_bytes'] for r in zips),all_candidate_expanded_bytes=None,installation_temporary_bound_bytes=None,missing_candidates=missing,missing_compressed_bytes=sum(r['size'] for r in missing),installation_attempts=0,installation_bytes=0))
m.dump('VERIFICATION.json',dict(previous048_050_051_manifests='PASS_UNCHANGED',all_five_whole_wheels_sha='PASS',requests_per_artifact='PASS_ONE_EACH',datasets_historical_request_number=next(a['historical_request_number'] for a in d['attempts'] if a['name']=='datasets'),stop_third_failure='PASS',raw_stderr='RETAINED_BYTES_SAFE_DECODE',historical047_two_URL_four_requests='FAIL_PRESERVED',historical050_stderr_defect='PRESERVED',native_probe='NOT_RUN',install='NOT_RUN',environment_exclusion='No site/cache/environment created; runtime partials/wheels excluded from backup'))
m.dump('RUNTIME_SHA256.json',dict(files=[dict(path=p.relative_to(m.ROOT).as_posix(),bytes=p.stat().st_size,sha256=m.m.sha(p)) for p in sorted(m.RUN.rglob('*')) if p.is_file()]))
lines=['# Smol CPU053 — third failure stop; original CPU goal not run','',
'The final authorized retrieval phase is closed. Exactly five requests, one per artifact, ran for %.3f seconds. datasets and draccus passed exact original URL/size/SHA validation. deepdiff, diffusers and einops each failed with curl56; after the third failure no further request ran. datasets was its historical second artifact request. Raw stdout/stderr/headers and each original command are retained; decoding uses UTF8 backslash replacement. No same-file retry or new phase occurred.'%d['elapsed_seconds'],'',
'Initial candidates:19 wheels,39090439 bytes. Initial C free:%d bytes; inherited original remaining:355860298 bytes. Network charge:%d bytes, within41943040. Each failure is charged full expected artifact size plus one byte, even when fewer bytes were retained. This is the enforced payload ceiling, not measured TLS/protocol overhead. Every retained partial is separately charged as disk. Historical050/051 costs remain included; no cleanup or budget reset.'%(d['initial_free_bytes'],d['network_charge_bytes']),'',
'|Artifact|curl exit|Saved bytes|Charged payload bytes|Whole SHA|','|---|---:|---:|---:|---|']
for a in d['attempts']: lines.append('|%s|%d|%d|%d|%s|'%(a['name'],a['returncode'],a['saved_bytes'],a['charged_upper_bytes'],'PASS' if a['verified'] else 'FAIL'))
lines+=['','Five verified full wheels are retained, including the original transformers/accelerate at050 and av at051 paths; no originals copied or redownloaded. Their true ZIP member sum is%d bytes. The17 missing wheels total%d compressed bytes. Their expansion, full transitive/lazy/extras closure and installation temporary-space bound remain UNKNOWN. Full installation cost cannot be proven within the remaining original512MiB budget. No installation admitted, no site created, no original probe executed; no additional dependency invented.'%(sum(r['zip_expanded_bytes'] for r in zips),sum(r['size'] for r in missing)),'','Missing artifacts (exact URL/size/SHA in ZIP_LEDGER.json):']
lines+=['- %s (%d bytes)'%(r['filename'],r['size']) for r in missing]
lines+=['','The unchanged original target remains genuine SmolVLAConfig state11/action4,H16/H4/n_obs1,IDENTITY; original processor/tokenizer synthetic-input execution; torchvision native operations,pyarrow,and real policy-class import. No model forward,training,simulation,weights,torch/CUDA download,host/user/vendor changes or Git mutation. Windows CPU validation would not qualify the original Linux frozen run. Historical047 two URLs/four requests FAIL and050 missing-stderr defect are preserved. No scientific/student-learning conclusion follows.','','Executed from C:/Users/28389/Desktop/doastraforgpt:','','```powershell','C:/Users/28389/anaconda3/python.exe -I -B -X utf8 research/b1_second_task_20261028/smol_cpu053/download.py','C:/Users/28389/anaconda3/python.exe -I -B -X utf8 research/b1_second_task_20261028/smol_cpu053/finalize.py','```','','Both process exits0 indicate structured closeout/offline verification, not native goal acceptance. Finalizer verifies all048/050/051 delivery/runtime hashes unchanged, all five whole-wheel SHA and ZIP sizes, one-request counts and third-failure stop. BUDGET.json accounts for every053 source/report/raw-log/wheel/partial with4096-byte rounded estimates plus charged network; rounding is an estimate, not measured allocation. Actual free space retains3GiB plus36450000 Root reserve.','','Read independently: project AGENTS,current .ops/PROJECT,full doastra-research skill,runtime-capabilities and project-map references,AGENT_WORKFLOW,OPS_PIPELINE_PROFILE,global OpsPipeline SKILL,and .ops/PROTOCOL. Root owns shared handoff/Git/provider; this child exclusively writes053 paths. Initial053 target absent; process inspection found only observing shell. Branch identity read only from .git/HEAD:codex/n20-repair-20261012; no Git command or mutation. No old running code modified.','','DELIVERY_SHA256.json enumerates exact source/report files for Root backup, excludes itself from self-hash (include the manifest itself when backing up), excludes all runtime wheels/partials/environments/credentials. No cloud-backup claim. Stop here: failed artifacts require new external network conditions and a new authorized bounded decision; no retry in this turn.']
(m.OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
for _ in range(5):
    files=[p for b in (m.CODE,m.OUT,m.RUN) for p in b.rglob('*') if p.is_file()]
    budget=dict(original_limit_bytes=536870912,inherited_remaining_bytes=m.INHERITED,inherited_charge_bytes=536870912-m.INHERITED,new_network_charged_upper_bytes=d['network_charge_bytes'],new_payload_reported_bytes=sum(int(a['stdout']) for a in d['attempts']),new_disk_logical_bytes=sum(p.stat().st_size for p in files),new_disk_cluster_rounded_estimate_bytes=m.disk(),remaining_conservative_bytes=m.INHERITED-d['network_charge_bytes']-m.disk(),phase_closed=True,download_phase_elapsed_seconds=d['elapsed_seconds'],network_cap_bytes=m.CAP,disk_floor_bytes=m.m.FLOOR,root_reserve_bytes=m.m.RESERVE,observed_free_bytes=shutil.disk_usage('C:/').free,known_zip_expansion_bytes=sum(r['zip_expanded_bytes'] for r in zips),complete_zip_expansion_bytes=None,install_temporary_bound_bytes=None,installation_attempts=0,installation_bytes=0)
    assert budget['remaining_conservative_bytes']>0 and budget['observed_free_bytes']>=m.m.FLOOR+m.m.RESERVE
    m.dump('BUDGET.json',budget)
    m.dump('DELIVERY_SHA256.json',dict(files=[dict(path=p.relative_to(m.ROOT).as_posix(),bytes=p.stat().st_size,sha256=m.m.sha(p)) for b in (m.CODE,m.OUT) for p in sorted(b.rglob('*')) if p.is_file() and p.name!='DELIVERY_SHA256.json'],excluded=['all .runtime/smol_cpu053 wheels/partials','all prior phase files and environment files','credentials']))
assert m.disk()==budget['new_disk_cluster_rounded_estimate_bytes']
assert sum(p.stat().st_size for b in (m.CODE,m.OUT,m.RUN) for p in b.rglob('*') if p.is_file())==budget['new_disk_logical_bytes']
print(json.dumps(budget,indent=2))
