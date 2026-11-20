"""Prepare the preserved R3 CPU job for the current single-chat executor.

Only local immutable files are written. No provider call or model import occurs.
The original cloud R3 archive and shared lifecycle implementations stay intact.
"""
from pathlib import Path
import argparse
import difflib
import hashlib
import json
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / 'reports/branch1_fresh120_prepare_20261023'
OUT = ROOT / 'reports/branch1_fresh120_prepare_20261024'
OWNER = '01a1599d-be9e-7ce3-ac0f-8ee307fef20c'
PRIOR = '01a11e67-45f2-75d1-ac54-8e365ce67942'
EVIDENCE = ROOT / 'reports/single_chat_execution_20261024/b1_r3'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rel(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = value if isinstance(value, str) else json.dumps(value, indent=2, ensure_ascii=False) + '\n'
    with path.open('x', encoding='utf-8', newline='\n') as f:
        f.write(text)


def replace_one(source, old, new):
    if source.count(old) != 1:
        raise ValueError('Unexpected predecessor interface: ' + old[:80])
    return source.replace(old, new, 1)


def prepare_sources():
    if OUT.exists():
        raise FileExistsError('Prepared successor exists; inspect it instead of regenerating')
    publication = read(EVIDENCE / 'PUBLICATION_RESULT.json')
    if publication['status'] != 'SOURCE_ASSET_PROVIDER_FULL_SHA_COMMITTED':
        raise ValueError('Actual R3 publication is not closed')
    packet = OLD / 'candidate_r3.tar'
    ref = publication['provider_receipt']
    if sha(packet) != ref['sha256'] or packet.stat().st_size != ref['bytes']:
        raise ValueError('R3 source differs from actual published bytes')
    changes = {}
    for name in ('plan.py', 'direct_live.py', 'direct_transport_v1.py',
                 'exchange_direct.py', 'active_slot_direct.py', 'entry.py'):
        source = (OLD / 'host' / name).read_text(encoding='utf-8')
        updated = source
        if name == 'plan.py':
            updated = replace_one(updated, 'from loopback_live import LoopbackLive,validate_route',
                                  'from direct_live import DirectLive,validate_route')
            updated = replace_one(updated, "OWNER='" + PRIOR + "'", "OWNER='" + OWNER + "'")
            updated = updated.replace('EXISTING_LOOPBACK_PROXY_NO_FALLBACK_V1', 'DIRECT_EXPLICIT_NO_FALLBACK_V1')
            updated = replace_one(updated, 'live_factory=LoopbackLive', 'live_factory=DirectLive')
            needle = "    packet=root/inputs['packet_path']"
            updated = replace_one(updated, needle,
                "    successor=read(root/inputs['successor_scope_path'])\n"
                "    if sha(root/inputs['successor_scope_path'])!=inputs['successor_scope_sha256']:\n"
                "        raise ValueError('Original successor scope changed')\n"
                "    if successor['finite_work']['new_CPU_assignments_max']!=1 or successor['finite_work']['automatic_replacement']!=0:\n"
                "        raise ValueError('Original successor bounds changed')\n"
                "    if b['source_sha256'][inputs['packet_path']]!='ab6bc6ce87b72db40801c455c502f63e6c7d04dbed19444beade1608fdc25523':\n"
                "        raise ValueError('Exact R3 packet required')\n" + needle)
        elif name == 'direct_live.py':
            updated += "\n\ndef validate_route(binding):\n    if binding.get('network_route')!='DIRECT_EXPLICIT_NO_FALLBACK_V1':\n        raise ValueError('Explicit direct binding required')\n    if binding.get('route_fingerprint')!='DIRECT_NO_CONFIGURED_PROXY':\n        raise ValueError('Exact direct route identity required')\n    direct.route()\n"
        elif name == 'exchange_direct.py':
            updated = replace_one(updated, "route_mode='EXISTING_LOOPBACK_PROXY'", "route_mode='DIRECT'")
        write(OUT / 'host' / name, updated)
        changes[name] = dict(before_sha256=sha(OLD/'host'/name), after_sha256=sha(OUT/'host'/name))
        if updated != source:
            write(OUT / 'diffs' / (name+'.diff'), ''.join(difflib.unified_diff(
                source.splitlines(True), updated.splitlines(True), fromfile='predecessor/'+name, tofile='successor/'+name)))
    launch = (OLD/'launch_retained.py').read_text(encoding='utf-8')
    write(OUT/'launch_retained.py', launch)
    original_scope = ROOT/'reports/project_review_merged_20261021/B1_DATA120_PREP_INPUT_READBACK_SCOPE_20261023.json'
    scope = read(original_scope)
    scope.update(owner_thread=OWNER, original_owner_thread=PRIOR,
        original_scope=dict(path=rel(original_scope), sha256=sha(original_scope)),
        authority='Human single-chat takeover plus existing R3 technical successor approval',
        revision='R3_SINGLE_CHAT_DIRECT_20261024')
    write(OUT/'SCOPE.json', scope)
    write(OUT/'SOURCE_PROVIDER_REF.json', ref)
    write(OUT/'HOST_ADAPTATION.json', dict(observed_at=datetime.now(timezone.utc).isoformat(),
        status='HOST_SOURCE_PREPARED_NO_CLOUD_CALLS', changes=changes,
        cloud_packet_unchanged=dict(path=rel(packet), sha256=sha(packet)),
        original_run_not_modified=True, new_owner=OWNER, logical_line_owner=PRIOR,
        changes_description=['effective execution owner','current direct route','R3 packet and successor scope binding'],
        no_global_settings_changed=True, new_VM=0))


def bind(sdk):
    sdk = Path(sdk).resolve()
    sdk.relative_to(ROOT)
    if not sdk.is_file():
        raise ValueError('Actual host-only SDK snapshot required')
    old = read(OLD/'HOST_BINDING.json')
    inputs = read(OLD/'INPUTS.json')
    packet = OLD/'candidate_r3.tar'
    inputs.update(scope_path=rel(OUT/'SCOPE.json'), scope_sha256=sha(OUT/'SCOPE.json'),
        successor_scope_path='reports/project_review_merged_20261021/B1_DATA120_PREP_SUCCESSOR_SCOPE_20261023.json',
        successor_scope_sha256=sha(ROOT/'reports/project_review_merged_20261021/B1_DATA120_PREP_SUCCESSOR_SCOPE_20261023.json'),
        packet_path=rel(packet),packet_sha256=sha(packet),source_publication_path=rel(OUT/'SOURCE_PROVIDER_REF.json'))
    for k, name in [('prep_config_sha256','PREP_CONFIG.json'),('drive_transport_sha256','drive_transport.py'),('namespace_sha256','NAMESPACE.json')]:
        inputs['job_config'][k]=sha(OLD/'candidate_r3'/name)
    inputs_path=OUT/'INPUTS.json'
    write(inputs_path, inputs)
    sources={}
    for name, digest in old['source_sha256'].items():
        if name.startswith(('scripts/', '.runtime/colab_cli_')):
            if sha(ROOT/name)!=digest:
                raise ValueError('Shared runtime changed: '+name)
            sources[name]=digest
    paths=list((OUT/'host').glob('*.py'))+[OUT/'launch_retained.py', OUT/'SCOPE.json', inputs_path,
        packet, OUT/'SOURCE_PROVIDER_REF.json', ROOT/inputs['successor_scope_path'], ROOT/inputs['unpack_path']]
    paths += [ROOT/v['path'] for v in inputs['t1_sources'].values()]
    for p in paths:sources[rel(p)]=sha(p)
    private=ROOT/'.runtime/b1_data120_r3_20261024/private_run001'
    b=dict(old, owner_thread=OWNER, original_owner_thread=PRIOR,
        network_route='DIRECT_EXPLICIT_NO_FALLBACK_V1',route_fingerprint='DIRECT_NO_CONFIGURED_PROXY',
        source_sha256=sources,inputs_path=rel(inputs_path), inputs_sha256=sha(inputs_path),
        run_dir=str(OUT/'run001'), private_dir=str(private),
        access_path=str(ROOT/'.runtime/drive_transport_20261021/private/short/access-b1.json'),
        sdk_credential_path=str(sdk),alias='b1-data120-r3-20261024-run001',
        original_contract_sha256=sha(OUT/'SCOPE.json'),entry_revision='B1_DATA120_R3_DIRECT_SINGLE_CHAT',
        parent_closed_host_binding_sha256=sha(OLD/'HOST_BINDING.json'))
    write(OUT/'HOST_BINDING.json',b)
    sys.path.insert(0,str(OUT/'host'))
    from plan import validate
    validate(OUT/'HOST_BINDING.json')
    print(json.dumps({'status':'HOST_BINDING_LOCAL_VALIDATION_PASS','binding':rel(OUT/'HOST_BINDING.json'),
        'sha256':sha(OUT/'HOST_BINDING.json'),'new_VM':0}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--sources',action='store_true');p.add_argument('--sdk');a=p.parse_args()
    if a.sources:prepare_sources()
    elif a.sdk:bind(a.sdk)
    else:p.error('Specify --sources or --sdk')
