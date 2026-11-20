"""Prepare/freeze diagnostics notebook; retain original launch/host lifecycle.

No provider methods or secret staging. Root uses original launch.py grant,
publish/reconcile, quota, submit and observe functions on this preparation.
"""
import argparse
import ast
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import time
import uuid
from research.act_eval_suffix_kaggle_20261026.prospective_mainline002_launch import launch as original
from . import diagnostics
from . import expanded_restore

ROOT = original.ROOT
SOURCE = ROOT / 'reports/act_eval_suffix_kaggle_20261026/prospective_mainline002_launch/prepared005'
SOURCE_SHA = '88d5b4c4bf21e5dd1291e90f93bac0669a22ab0ee9ad56b8261e34c718b6132c'
REPORT = ROOT / 'reports/act_eval_suffix_kaggle_20261026/prospective_mainline004_prefix_order'
PROVENANCE = ROOT / 'reports/act_eval_suffix_kaggle_20261026/prospective_mainline003_diagnostics/LOCAL_ENVIRONMENT_ARCHIVE.json'
HERE = Path(__file__).parent


def revision_overlay():
    old = original_payload()
    overlay = copy.deepcopy(old['overlay'])
    provenance = original.read(PROVENANCE)
    if (provenance.get('status') != 'LOCAL_ORIGINAL_TAR_FULL_SHA_VERIFIED'
            or provenance.get('sha256') != expanded_restore.ARCHIVE_SHA
            or provenance.get('bytes') != expanded_restore.ARCHIVE_BYTES
            or provenance.get('manifest_sha256') != expanded_restore.MANIFEST_SHA):
        raise ValueError('Actual original full archive proof required')
    revision = dict(schema='act-expanded-restore003.v1',
        training_mount='/kaggle/input/datasets/'+old['training_ref'].rsplit('/',1)[0],
        training_archive_sha256=expanded_restore.ARCHIVE_SHA, archive_provenance=provenance,
        sources={name: original.sha(HERE/name) for name in ('runner.py', 'expanded_restore.py', 'adapter.py', 'read_retry.py', 'process_chain.py')})
    revision_raw = json.dumps(revision, sort_keys=True, indent=2)+'\n'
    revision_sha = hashlib.sha256(revision_raw.encode()).hexdigest()
    prefix = 'research/act_eval_suffix_kaggle_20261026/prospective_mainline004_prefix_order/'
    for name in ('runner.py', 'expanded_restore.py', 'adapter.py', 'read_retry.py', 'process_chain.py', 'REVISION.json'):
        text = revision_raw if name == 'REVISION.json' else (HERE/name).read_bytes().decode()
        overlay[prefix+name] = dict(body=text, sha256=hashlib.sha256(text.encode()).hexdigest())
    runtime = 'research/act_eval_suffix_kaggle_20261026/prospective_mainline001/runtime.py'
    body = (HERE/'host_runtime.py').read_text(encoding='utf8')
    before = "command=[sys.executable,'-B','-s','-P','-m','research.act_eval_suffix_20261024.outer_launcher','--base',str(base)]"
    after = "command=[sys.executable,'-B','-s','-P',str(Path(__file__).resolve().parents[1]/'prospective_mainline004_prefix_order/runner.py'),'outer','--base',str(base),'--binding-sha',"+repr(revision_sha)+"]"
    if body.count(before) != 1:
        raise ValueError('Original runtime outer launch point differs')
    body = body.replace(before, after)
    overlay[runtime] = dict(body=body, sha256=hashlib.sha256(body.encode()).hexdigest())
    return overlay


def original_payload(source=SOURCE):
    source = Path(source)
    if original.sha(source / 'notebook.ipynb') != SOURCE_SHA:
        raise ValueError('Exact closed prepared005 notebook required')
    notebook = original.read(source / 'notebook.ipynb')
    tree = ast.parse(''.join(notebook['cells'][0]['source']))
    rows = [n for n in tree.body if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == 'payload' for t in n.targets)]
    if len(rows) != 1:
        raise ValueError('One original literal payload required')
    return ast.literal_eval(rows[0].value)


def check_science(payload):
    old = original_payload()
    allowed = {'context', 'cold', 'worker_base', 'provider_cap_evidence',
               'provider_cap_evidence_sha256', 'scope_path'}
    if {k:v for k,v in payload['config'].items() if k not in allowed} != {
            k:v for k,v in old['config'].items() if k not in allowed}:
        raise ValueError('Original scientific counts/budget differ')
    allowed_payload = {'home', 'config', 'grant_ref', 'grant', 'cap_raw', 'overlay'}
    if {k:v for k,v in payload.items() if k not in allowed_payload} != {
            k:v for k,v in old.items() if k not in allowed_payload}:
        raise ValueError('Original environment/source semantics differ')
    if payload['overlay'] not in (old['overlay'], revision_overlay()):
        raise ValueError('Only exact bound expanded runtime overlay allowed')
    for key in ('task_id', 'source_packet_sha256'):
        if payload['config']['context'][key] != old['config']['context'][key]:
            raise ValueError('Original scientific context differs')


def notebook(payload, nonce, *, ready):
    """The diagnostics source is embedded and SHA-bound, not a new dataset."""
    helper = Path(diagnostics.__file__).read_bytes()
    helper_sha = hashlib.sha256(helper).hexdigest()
    code = 'import time,json,hashlib\nfrom pathlib import Path\nstarted=time.monotonic()\n'
    code += 'payload=' + repr(payload) + '\n'
    code += 'diagnostic_source=' + repr(helper.decode()) + '\n'
    code += 'assert hashlib.sha256(diagnostic_source.encode()).hexdigest()==' + repr(helper_sha) + '\n'
    code += 'diag={"__name__":"act_diagnostics003"}\nexec(compile(diagnostic_source,"diagnostics003.py","exec"),diag)\n'
    code += 'def original_entry_bound(payload,started):\n'
    code += '    if not ' + repr(ready) + ': raise RuntimeError("DRAFT_NOT_FROZEN_NO_LAUNCH")\n'
    code += '    source=Path("/kaggle/input/datasets")/payload["input_ref"].rsplit("/",1)[0]/"bootstrap.py"\n'
    code += '    assert hashlib.sha256(source.read_bytes()).hexdigest()==payload["bootstrap_sha256"]\n'
    code += '    ns={"__name__":"act_mainline002_bootstrap"}\n'
    code += '    exec(compile(source.read_bytes(),str(source),"exec"),ns)\n'
    code += '    return ns["entry"](payload,started)\n'
    code += 'diag["run"](original_entry_bound,payload,started,"/kaggle/working/act_mainline004")\n'
    compile(code, 'act_mainline003', 'exec')
    return dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(
        name='python3', language='python', display_name='Python 3'),
        language_info=dict(name='python', version='3.13.16')),
        cells=[dict(id='mainline-'+nonce.replace('-', '')[:12], cell_type='code',
                    metadata={}, execution_count=None, outputs=[], source=code.splitlines(keepends=True))])


def prepare(target, ref='lotus30/act-mainline-prospective004'):
    target = Path(target).resolve(); target.relative_to(REPORT)
    if ref == original.read(SOURCE / 'PLAN.json')['ref'] or not ref.startswith('lotus30/'):
        raise ValueError('New root-owned notebook ref required')
    payload = original_payload(); check_science(payload)
    plan = original.read(SOURCE / 'PLAN.json')
    nonce = str(uuid.uuid4()); worker = '/tmp/act_mainline_'+nonce.replace('-', '')
    payload['home'] = '/tmp/act_mainline_launch_'+nonce.replace('-', '')
    cfg = payload['config']; cfg['context'].update(notebook_uuid=nonce, endpoint=ref+'/version/1')
    cfg.update(cold=worker, worker_base=worker, provider_cap_evidence=worker+'/PROVIDER_CAP_EVIDENCE.json',
               scope_path=worker+'/PROSPECTIVE_SCOPE.json')
    cfg.pop('provider_cap_evidence_sha256', None)
    payload['grant_ref'] = ref+'-grant001/1'
    payload.pop('grant', None); payload.pop('cap_raw', None)
    payload['overlay'] = revision_overlay()
    check_science(payload)
    target.mkdir(parents=True, exist_ok=False); (target / 'input').mkdir()
    for name, row in plan['input_files'].items():
        if original.file_row(SOURCE / 'input' / name) != row:
            raise ValueError('Original local input differs')
        os.link(SOURCE / 'input' / name, target / 'input' / name)
    original.save(target / 'PAYLOAD_DRAFT.json', payload)
    plan.update(ref=ref, nonce=nonce, draft_sha256=original.sha(target/'PAYLOAD_DRAFT.json'),
        inputs=[payload[k] for k in ('runtime_ref', 'training_ref', 'input_ref', 'grant_ref')],
        diagnostics_sha256=original.sha(Path(diagnostics.__file__)),
        diagnostic_generator_sha256=original.sha(__file__), source_notebook_sha256=SOURCE_SHA)
    plan['host_runtime_sha256'] = original.sha(HERE/'host_runtime.py')
    plan['revision_sources'] = {name:original.sha(HERE/name) for name in ('runner.py','expanded_restore.py','adapter.py','read_retry.py','process_chain.py')}
    plan['archive_provenance_sha256'] = original.sha(PROVENANCE)
    original.save(target / 'PLAN.json', plan)
    original.save(target / 'notebook.DRAFT.ipynb', notebook(payload, nonce, ready=False))
    original.save(target / 'INTEGRATION.json', dict(status='DRAFT_NOT_SUBMITTED_NO_FRESH_GRANT',
        original_source=str(SOURCE), source_notebook_sha256=SOURCE_SHA,
        original_entry_sha256=payload['bootstrap_sha256'], source_packet_sha256=payload['source_packet']['sha256'],
        changes=['new nonce/endpoint', 'fresh grant required', 'notebook-side bounded diagnostic finally',
                 'source-bound outer argv and original prepare restore callback', 'original full-member verified mounted training assets'],
        dataset_creates=0, provider_calls=0, submitted=False, automatic_replay=False))
    original.check(target)
    return dict(status='DRAFT_PREPARED_NO_PROVIDER_CALLS', base=str(target), nonce=nonce)


def freeze(target, quota):
    """Consume ROOT's fresh original grant publication/readback and quota receipt."""
    target = Path(target).resolve(); target.relative_to(REPORT)
    plan = original.check(target); payload = original.read(target/'PAYLOAD_DRAFT.json')
    check_science(payload)
    if plan['diagnostics_sha256'] != original.sha(Path(diagnostics.__file__)) or plan['diagnostic_generator_sha256'] != original.sha(__file__):
        raise ValueError('Diagnostic source changed; new preparation required')
    if plan['source_notebook_sha256'] != SOURCE_SHA:
        raise ValueError('Original notebook binding differs')
    if plan['host_runtime_sha256'] != original.sha(HERE/'host_runtime.py'): raise ValueError('New host runtime source differs')
    if plan['revision_sources'] != {name:original.sha(HERE/name) for name in ('runner.py','expanded_restore.py','adapter.py','read_retry.py','process_chain.py')} or plan['archive_provenance_sha256'] != original.sha(PROVENANCE):
        raise ValueError('Bound restore source/provenance changed')
    quota = Path(quota).resolve(); q = original.read(quota)
    if (q.get('status') != 'ACT_MAINLINE002_TIME_QUOTA_VERIFIED_ADMISSION_PENDING'
            or q.get('time_quota_verified') is not True or q.get('provider_verified') is not False
            or q.get('provider_admission') != 'PROVIDER_ADMISSION_PENDING'
            or q.get('chosen_cap_seconds') != 14400 or not 0 <= time.time()-q['observed_epoch'] <= 300):
        raise ValueError('Original fresh quota/admission evidence required')
    seconds = q['quota_seconds']
    if any(not math.isfinite(x) or x < 0 for x in seconds.values()) or seconds['total_time_allowed']-seconds['time_used']-seconds['time_reserved'] < 14400:
        raise ValueError('Original finite quota unavailable')
    grant = original.read(target/'GRANT_IDENTITY.json')
    receipt = original.read(target/'grant_publish/READBACK.json')
    if (receipt.get('status') != 'PRIVATE_VERSION1_FULL_BYTES_VERIFIED'
            or receipt['ref'] != payload['grant_ref'] or receipt['files'] != {'access.json': grant['file']}
            or grant['expires_at_epoch'] <= time.time()+2400):
        raise ValueError('Fresh short grant full-byte readback required')
    for path in (target/'grant/upload/access.json', target/'grant_publish/readback/access.json'):
        if original.file_row(path) != grant['file']:
            raise ValueError('Actual short grant bytes differ')
    # Existing source input was fully verified at publication; root submit rechecks its index/private version.
    source_receipt = SOURCE.parent/'prepared004/input_publish/READBACK.json'
    reused = original.read(source_receipt)
    if reused.get('status') != 'PRIVATE_VERSION1_FULL_BYTES_VERIFIED' or reused['ref'] != payload['input_ref'] or reused['files'] != plan['input_files']:
        raise ValueError('Original exact input readback unavailable')
    payload['grant'] = grant['file']; payload['cap_raw'] = quota.read_bytes().decode()
    payload['config']['provider_cap_evidence_sha256'] = original.sha(quota)
    check_science(payload)
    original.save(target/'notebook.ipynb', notebook(payload, plan['nonce'], ready=True))
    original.save(target/'CAP_EVIDENCE.json', q)
    host = dict(payload['config'], local_host_runtime_sha256=original.sha(HERE/'host_runtime.py'), cold=str(original.old.COLD), provider_cap_evidence=str(quota),
                scope_path=str(Path(original.old.__file__).with_name('SCOPE.json')))
    original.save(target/'HOST_CONFIG.json', host)
    frozen = dict(ref=plan['ref'], notebook_sha256=original.sha(target/'notebook.ipynb'),
        quota_sha256=original.sha(quota), quota_path=str(quota), inputs=plan['inputs'],
        plan_sha256=original.sha(target/'PLAN.json'), host_config_sha256=original.sha(target/'HOST_CONFIG.json'),
        private=True, gpu=True, internet=True, cap=14400, retry=False,
        provider_admission='PROVIDER_ADMISSION_PENDING', allocated=False,
        diagnostics_sha256=plan['diagnostics_sha256'], generator_sha256=plan['diagnostic_generator_sha256'],
        reused_input_receipt_sha256=original.sha(source_receipt), grant_readback_sha256=original.sha(target/'grant_publish/READBACK.json'))
    original.save(target/'FROZEN.json', frozen)
    return dict(status='FROZEN_NOT_SUBMITTED', ref=plan['ref'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['prepare', 'freeze'])
    p.add_argument('--base', type=Path, required=True); p.add_argument('--quota-receipt', type=Path)
    p.add_argument('--ref', default='lotus30/act-mainline-prospective004')
    a = p.parse_args()
    print(json.dumps(prepare(a.base, a.ref) if a.command == 'prepare' else freeze(a.base, a.quota_receipt)))
