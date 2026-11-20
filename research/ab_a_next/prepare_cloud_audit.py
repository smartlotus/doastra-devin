"""Prepare, but never submit, a private CPU notebook for the historical audit."""
import base64
import csv
import hashlib
import json
from pathlib import Path


RUN_ID = 'ab_a_next_a1_population_20261112_002'
CONTRACTS = {
    'A03': 'b5f666e4541b890ce8d7e6c29f3dd9d824d423ae73716c86ac6e446767d2d9e0',
    'A04': 'ad535940bd6c10a25af87bf4291f2705395d31038bac66d5f48ce779fc6bc637',
}


def sha(body):
    return hashlib.sha256(body).hexdigest()


def prepare(task):
    folder = task/'plans/20261112_ab_a_next/cloud_audit_002'
    if folder.exists():
        raise FileExistsError('Preserve the prepared proposal identity')
    source = (task/'research/ab_a_next/cloud_journal_audit.py').read_bytes()
    lock_path = task/'reports/ab_a_next/evidence_lock/ARCHIVE_HASHES.json'
    locked = json.loads(lock_path.read_bytes())
    entries = [dict(row, contract=CONTRACTS['A03' if 'a03_mechanism' in row['run_id'] else 'A04'])
               for row in locked['archives'] if 'a03_mechanism' in row['run_id'] or row['run_id'].endswith('a04_pair_20261111_002')]
    assert len(entries) == 5 and sum(row['member_count'] for row in entries) == 667
    project = task.parents[1]
    with (task/'reports/ab_a_next/evidence_lock/EVIDENCE_LEDGER.csv').open(encoding='utf8', newline='') as stream:
        ledger = {row['path']: row for row in csv.DictReader(stream)}
    for entry in entries:
        relative = ('.runtime/ab_a_cloud/'+entry['run_id']+'/ci_publisher/ACCEPTANCE.json'
                    if 'a03_mechanism' in entry['run_id'] else '.runtime/ab_a_native_env/reports/ab_a/A04/FORMAL_ACCEPTANCE_002.json')
        accepted_body = (project/relative).read_bytes()
        assert sha(accepted_body) == ledger[relative]['sha256']
        accepted = json.loads(accepted_body)['result']
        if 'a03_mechanism' in entry['run_id']:
            entry['expected_unit_ids'] = [row['unit_id'] for row in accepted['episodes']]
        else:
            entry['expected_slots'] = [row['slot'] for row in accepted['pair_labels']['rows']]
    sources = [row['compute']['ref']+'/1' for row in entries]
    pins = dict(run_id=RUN_ID, archives=entries)
    pins_body = json.dumps(pins, separators=(',', ':'), allow_nan=False).encode()
    # This notebook has no submission function. It is held locally behind the
    # current explicit NO_LAUNCH/provider-mutation boundary in AB11.12.
    code = '''from pathlib import Path
import base64, hashlib, json, os, platform, tarfile, time
assert Path.cwd().resolve() == Path('/kaggle/working'), 'Cloud working directory required'
os.environ['OMP_NUM_THREADS'] = '1'
RUN_ID = {run_id!r}
work = Path('/kaggle/working') / RUN_ID
work.mkdir(exist_ok=False)
started = time.monotonic()
deadline = started + 900
module_body = base64.b64decode({source!r})
assert hashlib.sha256(module_body).hexdigest() == {source_sha!r}
scope = {{'__name__': 'ab_a_next_readonly_audit'}}
exec(compile(module_body, 'cloud_journal_audit.py', 'exec'), scope)
pins_body = base64.b64decode({pins!r})
assert hashlib.sha256(pins_body).hexdigest() == {pins_sha!r}
pins = json.loads(pins_body)
(work/'INPUTS.json').write_bytes(pins_body)
(work/'cloud_journal_audit.py').write_bytes(module_body)
inventory, completed, counts, seen_units, root_sets = [], [], [], set(), {{'A03':set(),'A04':set()}}
current_source, error = None, None
try:
    for index, entry in enumerate(pins['archives'], 1):
        current_source = entry['run_id']
        assert time.monotonic() < deadline, 'CPU audit deadline reached'
        candidates = list(Path('/kaggle/input').rglob(entry['uploaded']['name']))
        assert len(candidates) == 1, 'Exact pinned archive missing or ambiguous'
        result = scope['audit_one'](candidates[0], entry, deadline)
        body = (json.dumps(result, separators=(',', ':'), allow_nan=False)+'\\n').encode()
        assert len(body) <= 256*1024, 'Compact result exceeds individual bound'
        name = 'POPULATION_AUDIT_%03d.json' % index
        (work/name).write_bytes(body)
        (Path('/kaggle/working')/name).write_bytes(body)
        inventory.append({{'name':name, 'bytes':len(body), 'sha256':hashlib.sha256(body).hexdigest()}})
        cohort = 'A03' if 'a03_mechanism' in entry['run_id'] else 'A04'
        for row in result['result']['rows']:
            unit_id = row['unit_id'] if cohort == 'A03' else row['cut_id']
            assert unit_id not in seen_units, 'Duplicate population unit across sources'
            seen_units.add(unit_id)
            root_sets[cohort].add(row['root_id'])
        completed.append(current_source)
        counts.append(len(result['result']['rows']))
        print(json.dumps({{'completed_source':current_source, 'rows':counts[-1]}}), flush=True)
    assert counts == [72,72,72,72,32] and len(seen_units) == 320
    assert len(root_sets['A03']) == 24 and len(root_sets['A04']) == 16
    assert time.monotonic() < deadline, 'CPU audit deadline reached'
except Exception as failure:
    error = {{'type':type(failure).__name__, 'message':str(failure)[:300]}}
# Preserve costs and completed source receipts even on a timeout or parse failure.
finalization_deadline = time.monotonic()+60
runtime = {{'run_id':RUN_ID, 'active_seconds':time.monotonic()-started,
    'runtime':platform.platform(), 'cpu':platform.processor(), 'logical_cpus':os.cpu_count(),
    'source_sha256':{source_sha!r}, 'pins_sha256':{pins_sha!r},
    'native_calls':0, 'policy_queries':0, 'optimizer_updates':0, 'model_loads':0,
    'automatic_replay':False, 'result_inventory':inventory, 'completed_sources':completed,
    'remaining_planned_sources':[entry['run_id'] for entry in pins['archives'] if entry['run_id'] not in completed],
    'current_source':current_source, 'error':error, 'population_rows_completed':sum(counts),
    'root_clusters':{{key:len(value) for key,value in root_sets.items()}},
    'status':'CPU_COMPUTED_DURABLE_UPLOAD_PENDING' if error is None else 'PARTIAL_OR_FAILED_DURABLE_UPLOAD_PENDING',
    'active_wall_cap_seconds':900, 'finalization_wall_cap_seconds':60}}
(work/'COMPUTE.json').write_text(json.dumps(runtime, separators=(',', ':'))+'\\n')
(Path('/kaggle/working')/'AUDIT_COMPUTE_RECEIPT.json').write_text(json.dumps(runtime, separators=(',', ':'))+'\\n')
manifest = [{{'name':path.name,'bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}}
    for path in sorted(work.iterdir())]
(work/'MANIFEST.json').write_text(json.dumps({{'files':manifest}}, separators=(',', ':'))+'\\n')
temporary = Path('/kaggle/working')/(RUN_ID+'.tar.gz')
with tarfile.open(temporary, 'x:gz') as archive:
    for path in sorted(work.iterdir()):
        assert time.monotonic() < finalization_deadline, 'Finalization cap exceeded; preserve prior compute receipt'
        archive.add(path, arcname=path.name, recursive=False)
archive_sha = hashlib.sha256(temporary.read_bytes()).hexdigest()
archive = temporary.with_name('doastra_'+RUN_ID+'_'+archive_sha[:16]+'.tar.gz')
temporary.rename(archive)
receipt = dict(runtime,
    archive={{'name':archive.name,'bytes':archive.stat().st_size,'sha256':archive_sha}},
    durable_accepted=False, full_byte_readback_required=True)
(Path('/kaggle/working')/'AUDIT_COMPUTE_RECEIPT.json').write_text(json.dumps(receipt, separators=(',', ':'))+'\\n')
print(json.dumps({{'status':receipt['status'],'archive':receipt['archive']}}))
'''.format(run_id=RUN_ID, source=base64.b64encode(source).decode(), source_sha=sha(source),
           pins=base64.b64encode(pins_body).decode(), pins_sha=sha(pins_body))
    compile(code, 'planned_cloud_audit.py', 'exec')
    notebook = dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3')),
                    cells=[dict(cell_type='code', execution_count=None, metadata={}, outputs=[], source=code.splitlines(keepends=True))])
    notebook_body = (json.dumps(notebook, separators=(',', ':'))+'\n').encode()
    proposal = dict(schema='ab-a-next-cpu-audit-proposal-v1', status='PREPARED_NOT_SUBMITTED', execution_enabled=False,
        run_id=RUN_ID, ref='lotus30/doastra-ab-a-next-a1-audit-20261112-002',
        purpose='Outcome-independent read of all 288 A03 journals and all 32 A04 slots, including 60 branch journals',
        kernel_sources=sources, enable_gpu=False, enable_tpu=False, enable_internet=False, is_private=True,
        session_timeout_seconds=1800, audit_active_wall_seconds_cap=900, finalization_wall_seconds_cap=60,
        cap_enforcement='Cooperative deadline checks plus provider lease; no claim of an OS CPU-time limit',
        cap_is_measured_completion_estimate=False,
        new_native_controls_cap=0, new_policy_queries_cap=0, new_optimizer_updates_cap=0, new_model_loads_cap=0,
        inputs=dict(archive_count=5, member_count=667, compressed_bytes=sum(row['uploaded']['bytes'] for row in entries),
                    lock_sha256=sha(lock_path.read_bytes()), pins_sha256=sha(pins_body)),
        notebook=dict(name='notebook.ipynb', bytes=len(notebook_body), sha256=sha(notebook_body)),
        parser=dict(path='research/ab_a_next/cloud_journal_audit.py', bytes=len(source), sha256=sha(source)),
        result_limits=dict(individual_json_bytes=256*1024, total_host_download_bytes=1536*1024,
                           local_archive_download_allowed=False),
        durable_destination=dict(provider='Google Drive', folder_id=entries[0]['folder_id'],
            route='Existing cloud-to-cloud publisher; fresh run binding required after explicit approval',
            acceptance='Exact provider file ID, archive manifest, byte count and full byte SHA-256 readback'),
        stop_and_reconcile='On partial/failure retain this run and costs. Never resubmit automatically or replay source science.',
        owner='Root only: submission, archive transfer, durable acceptance and host collection',
        supersedes='cloud_audit_001 was an unsubmitted draft with no provider effects or scientific cost',
        authorization_required='AB11.12 README common-gate item 5 and A executor section 0 exclude new provider mutation. Request explicit CPU audit plus Drive archive approval.',
        automatic_replay=False)
    folder.mkdir(parents=True)
    for name, body in (('INPUTS.json', pins_body), ('notebook.ipynb', notebook_body),
                       ('PROPOSAL.json', (json.dumps(proposal, indent=2)+'\n').encode())):
        (folder/name).write_bytes(body)
    return dict(status=proposal['status'], run_id=RUN_ID, sources=len(sources), notebook_bytes=len(notebook_body))


if __name__ == '__main__':
    print(json.dumps(prepare(Path.cwd()), separators=(',', ':')))
