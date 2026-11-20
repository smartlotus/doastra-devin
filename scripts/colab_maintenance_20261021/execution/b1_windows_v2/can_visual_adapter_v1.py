"""CAN-VISUAL-ACTION-V1: host-only mapping of the exact frozen Linux supervisor."""
import copy
import hashlib
import json
from pathlib import Path
import tarfile
import time
from binding import ROOT,POLICY,read,sha,write,load_module
from consumer import guard_identity
from contents_readback_v6 import ReadbackLiveV6 as Live
from send_diagnostics_v3 import protected_error as private_error
from host_runner import acquire,closeout
from can_compact_size_v2 import admit
from can_visual_audit_v1 import audit_visual_and_payloads

PACKET='reports/branch3_can_r2_20261020/can_visual_action_prepare_v1/SCIENCE_HANDOFF_R2.json'
PACKET_SHA='ec45f008cfd7caec31c41c315d7ac83325d91753579e9aa76d252077b16a2f70'
OWNER='01a15680-b37d-7193-9190-f5410765f9a7'
SCOPE='CAN-VISUAL-ACTION-V1'


def source_packet(root=ROOT):
    root=Path(root)
    if sha(root/PACKET)!=PACKET_SHA:raise ValueError('Visual handoff changed')
    packet=read(root/PACKET);candidate=packet['candidate']
    for key in ('candidate','pure_archive_builder','cold_template'):
        item=packet[key]
        if sha(root/item['path'])!=item['sha256']:raise ValueError('Visual source binding differs:'+key)
    c=read(root/candidate['path'])
    for name,digest in packet['source_files'].items():
        if sha(root/name)!=digest or c['source_files'].get(name)!=digest:raise ValueError('Visual science source differs')
    for name,item in packet['reference_files'].items():
        if sha(root/name)!=item['sha256']:raise ValueError('Visual baseline reference differs')
    for item in c['auxiliary_files'].values():
        if sha(root/item['path'])!=item['sha256']:raise ValueError('Visual auxiliary differs')
    if c['call_caps']!=packet['call_caps'] or c['max_allocations']!=0 or c['launch_authorized'] is not False:raise ValueError('Original preparation candidate required')
    return packet,c


def validate(path,ticket_path=None,root=ROOT,require_access=True):
    root=Path(root);b=read(path);packet,c=source_packet(root)
    for name in ('can_visual_adapter_v1.py','can_visual_audit_v1.py','can_compact_size_v2.py'):
        p=Path(__file__).with_name(name)
        if b['source_sha256'].get(p.relative_to(ROOT).as_posix())!=sha(p):raise ValueError('Explicit compact-size V2 source binding required')
    if b.get('ownership_revision')!='REJECT_PREEXISTING_ENDPOINT_V2':raise ValueError('Explicit Can ownership v2 required')
    if (b.get('schema')!='doastra.can.visual.windows.host_binding.v1' or b.get('scope')!=SCOPE or b.get('owner_thread')!=OWNER
            or b.get('packet_sha256')!=PACKET_SHA or b.get('policy_mode')!=POLICY
            or b.get('user_time_cap')!='NO_USER_CAP' or b.get('user_CU_cap')!='NO_USER_CAP'
            or b.get('scientific_task_id')!='CAN_VISUAL_ACTION_V1'
            or b.get('sdk_request')!={'variant':'DEFAULT','accelerator':'NONE','shape':0}):
        raise ValueError('Exact Can diagnostic CPU-only Windows binding required')
    for name,digest in b['source_sha256'].items():
        p=(root/name).resolve();p.relative_to(root.resolve())
        if sha(p)!=digest:raise ValueError('Can host source differs: '+name)
    for key in ('run_dir','private_dir','access_path','sdk_credential_path'):Path(b[key]).resolve().relative_to(root.resolve())
    if b.get('qualification_only') is False and (Path(b['canonical_project_root']).resolve()!=root or not (root/'.git').exists()):
        raise ValueError('Canonical project/default public lock required')
    if require_access:
        access=read(b['access_path'])
        if set(access)!={'access_token','expires_at_epoch','scopes'} or access['expires_at_epoch']<=time.time()+300:
            raise ValueError('Actual Can immutable short credential unavailable')
    if ticket_path:
        expected=dict(status='CAN_VISUAL_ACTION_WINDOWS_ADMITTED',scope=SCOPE,owner_thread=OWNER,
            host_binding_sha256=sha(path),science_packet_sha256=PACKET_SHA,candidate_sha256=packet['candidate']['sha256'],resource_policy_mode=POLICY,
            user_time_cap='NO_USER_CAP',user_CU_cap='NO_USER_CAP',hardware='CPU',accelerator='NONE',
            actual_native_authorized=True,max_new_assignments=1,replacement_attempts=0)
        if any(read(ticket_path).get(k)!=v for k,v in expected.items()):raise ValueError('Fresh Can-only ticket and old-route closure required')
    return b,packet,c


def native_package(b,packet,parent,owned,session,ticket_path,private):
    c=copy.deepcopy(parent)
    policy=load_module(ROOT/'extensions/can_r2/min_path_policy.py','can_original_actual_boundaries')
    expiry=read(b['access_path'])['expires_at_epoch']
    boundaries=policy.actual_boundaries(dict(actual_access_expires_epoch=expiry),
        dict(actual_runtime_proxy_expires_epoch=session.token_expires_at.timestamp()))
    c.update(endpoint=owned['endpoint'],allocation_epoch=owned['requested_epoch'],**boundaries)
    c.update(resource_grant_sha256=sha(ticket_path),runtime_revision='CAN-VISUAL-ACTION-V1',
        activation_mechanism='Original frozen Linux supervisor via exact new Windows host ticket',
        local_sources=b['source_sha256'])
    c.update(status=packet['remote']['status_when_authorized'],launch_authorized=True,max_allocations=1)
    c.update(historical_candidate_sha256=parent.get('candidate_sha256'),candidate_sha256=packet['candidate']['sha256'],runtime_sources=b['source_sha256'])
    allowed={'endpoint','allocation_epoch','resource_grant_sha256','runtime_revision','activation_mechanism','local_sources','status','launch_authorized','max_allocations','candidate_sha256','runtime_sources'}|set(boundaries)
    if any(c[k]!=v for k,v in parent.items() if k not in allowed):raise ValueError('Visual scientific projection changed')
    if c['status']!='FROZEN_CAN_VISUAL_ACTION_V1' or c['job']!='CAN_VISUAL_ACTION_V1':raise ValueError('Never dispatch a CANDIDATE template')
    target=Path(private)/'NATIVE_CONTRACT.json';write(target,c)
    raw=target.read_bytes();archive=Path(private)/'SOURCE_PACKAGE.tar.gz'
    packer=load_module(ROOT/packet['pure_archive_builder']['path'],'can_original_pure_archive')
    packer.build_archive(c,raw,archive)
    with tarfile.open(archive) as tf:
        members=tf.getnames()
        if len(members)!=30 or read_json_member(tf,'NATIVE_CONTRACT.json')!=c:raise ValueError('Actual original Can packer closure differs')
        for name,digest in packet['source_files'].items():
            if hashlib.sha256(tf.extractfile('source/'+name).read()).hexdigest()!=digest:raise ValueError('Cold Can archive source differs: '+name)
    return c,archive,sha(target)


def read_json_member(tf,name):return json.loads(tf.extractfile(name).read())


def verify_compact(archive,metadata,destination,packet):
    if Path(archive).stat().st_size!=metadata['bytes'] or sha(archive)!=metadata['sha256']:
        raise ValueError('Compact Can archive byte identity differs')
    destination=Path(destination);destination.mkdir(exist_ok=False)
    with tarfile.open(archive) as tf:
        members=tf.getmembers();names=[m.name for m in members]
        if len(names)!=len(set(names)):raise ValueError('Duplicate compact evidence member')
        manifest=read_json_member(tf,'EVIDENCE_MANIFEST.json')
        if set(names)!=set(manifest)|{'EVIDENCE_MANIFEST.json'}:raise ValueError('Compact complete-member manifest differs')
        for m in members:
            rel=Path(m.name.replace('\\','/'))
            if not m.isfile() or rel.is_absolute() or '..' in rel.parts or ':' in m.name:raise ValueError('Unsafe compact member')
            target=destination/rel;target.parent.mkdir(parents=True,exist_ok=True)
            with tf.extractfile(m) as source,target.open('xb') as output:
                import shutil;shutil.copyfileobj(source,output)
            if m.name!='EVIDENCE_MANIFEST.json':
                ref=manifest[m.name]
                if target.stat().st_size!=ref['bytes'] or sha(target)!=ref['sha256']:raise ValueError('Compact member differs: '+m.name)
    from extensions.can_r2.native_accounting import read_history
    summary,rows=read_history(destination/'run/native_calls');caps=packet['call_caps']
    if summary['caps']!=caps or summary['pending'] is not None or summary['failed'] or summary['charged']!=summary['confirmed']:
        raise ValueError('Native ledger incomplete/UNKNOWN or changed caps')
    total={k:0 for k in caps}
    for row in rows:
        if row['status']!='COMPLETE_CONFIRMED' or row['reserved']!=row['confirmed'] or any(row.get('unknown',{}).values()):
            raise ValueError('Native transaction is not complete confirmed')
        for key,amount in row['confirmed'].items():total[key]+=amount
    if total!=summary['confirmed'] or any(type(n) is not int or n<0 or n>caps[k] for k,n in total.items()):
        raise ValueError('Native ledger row sums/caps differ')
    candidate=read(ROOT/packet['candidate']['path'])
    labels=['baseline','baseline_repeat']+[x['id'] for x in candidate['conditions']]
    reset=[];controls=[]
    path=destination/'run/RESET_DELTAS.jsonl'
    if path.exists():reset=[json.loads(line) for line in path.read_text().splitlines()]
    if [r['label'] for r in reset]!=labels[:len(reset)] or len(reset)>16:raise ValueError('Reset order/count differs')
    for row in reset:
        counts=row['counts']
        if any(counts[k]!=1 for k in ('reset_data','flat_set','flat_get')) or any(counts[k]!=2 for k in ('state_get','model_state_get')):raise ValueError('Reset exact delta differs')
        if any(counts[k]!=0 for k in ('physics','split_step','model_factory','data_factory','mjr_context','gl_context','scene_factory')):raise ValueError('Reset zero-call delta differs')
    path=destination/'run/MEASUREMENTS.jsonl'
    if path.exists():controls=[json.loads(line) for line in path.read_text().splitlines() if json.loads(line).get('kind')=='calibration']
    if [r['condition'] for r in controls]!=[x['id'] for x in candidate['conditions']][:len(controls)] or len(controls)>14:raise ValueError('Visual control order/count differs')
    for row in controls:
        counts=row['control_native_delta']
        if counts['physics']!=25 or counts['split_step']!=0:raise ValueError('Control exact physics delta differs')
        if any(counts[k]!=0 for k in ('reset_data','flat_set','model_factory','data_factory','mjr_context','gl_context','scene_factory')):raise ValueError('Control zero-call delta differs')
    signatures=[]
    path=destination/'run/BOUND_SIGNATURES.jsonl'
    if path.exists():signatures=[json.loads(line) for line in path.read_text().splitlines()]
    candidate=read(ROOT/packet['candidate']['path'])
    order=hashlib.sha256(json.dumps(candidate['observation_contract']['order'],separators=(',',':')).encode()).hexdigest()
    if [v['label'] for v in signatures]!=[v['label'] for v in reset]:raise ValueError('Visual signature/reset labels differ')
    for value,row in zip(signatures,reset):
        component=value['component_sha256']
        if len(component)!=64 or any(ch not in '0123456789abcdef' for ch in component):raise ValueError('Malformed full component hash')
        fingerprint=read(destination/'run/components'/ (value['label']+'_final')/'FINGERPRINT_AND_PAYLOADS.json')['fingerprint']
        if hashlib.sha256(json.dumps(fingerprint,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()!=component:
            raise ValueError('Full component fingerprint does not match signature')
        bound=hashlib.sha256(json.dumps(dict(component_sha256=component,ordered_names_sha256=order),sort_keys=True,separators=(',',':')).encode()).hexdigest()
        if value['ordered_names_sha256']!=order or value['bound_signature']!=bound or row['start_signature']!=bound:
            raise ValueError('Visual full component/order binding differs')
    return dict(complete_member_count=len(manifest),ledger_transactions=len(rows),confirmed=total,
        bound_signatures=[v['bound_signature'] for v in signatures],
        reset_rows=len(reset),control_rows=len(controls),full_raw_locally_verified=False)


def release_then_readback(b,run,provider,capture,adapters,ref):
    released=closeout(b,run,provider,capture,adapters)
    write(run/'RELEASE_BEFORE_INDEPENDENT_READBACK.json',released)
    if released['status']!='RELEASE_CONFIRMED':raise RuntimeError('Exact release unconfirmed; no acceptance')
    if adapters.drive.verify_bytes(ref['file_id'],ref['sha256'],ref['bytes'])!=ref['bytes']:raise ValueError('Visual independent full raw bytes differ')
    write(run/'INDEPENDENT_FULL_READBACK.json',dict(artifact=ref,release_preceded_readback=True,epoch=time.time()))


def verify_observation_success(destination,parent):
    folder=Path(destination)/'run';order=read(folder/'OBSERVATION_ORDER.json')
    expected=parent['observation_contract']['order']
    digest=hashlib.sha256(json.dumps(expected,separators=(',',':')).encode()).hexdigest()
    if order['order']!=expected or order['sha256']!=digest:raise ValueError('Actual observation order differs')
    rows=[read(p) for p in sorted((folder/'observations').glob('update_*.json'))]
    forced=set()
    for row in rows:
        if (row.get('order_sha256')!=digest or row.get('scientific_callbacks_restored') is not True
                or row.get('error_type') is not None or row.get('oracle_failure') is not None):
            raise ValueError('Observation callback/oracle failure')
        if row.get('force'):
            if not row.get('independent_legacy_oracle'):raise ValueError('Forced observation oracle evidence absent')
            forced.add(row['generation'])
    if not set(['baseline','baseline_repeat']+[x['id'] for x in parent['conditions']]).issubset(forced):
        raise ValueError('Sixteen forced initialization observation records required')
    return dict(update_records=len(rows),forced_generations=sorted(forced),order_sha256=digest)


def execute(b,packet,parent,guard,observation,run,private,provider,capture,adapters,binding_path,ticket_path):
    owned=acquire(b,guard,run,provider,capture,adapters,binding_path,ticket_path,validate)
    session=adapters.store.get(b['alias'])
    if session is None or session.endpoint!=owned['endpoint']:raise ValueError('Exact original Can endpoint/alias differs')
    c,archive,anchor=native_package(b,packet,parent,owned,session,ticket_path,private)
    base=packet['remote']['base'];remote_bundle='/content/can_windows_'+owned['notebook_uuid'].replace('-','')+'.tar.gz'
    token_path=c['storage']['token_private_path'];client=adapters.contents(session);runtime=adapters.runtime(session)
    write(run/'NATIVE_PACKAGE.json',dict(contract_sha256=anchor,source_archive_sha256=sha(archive),bytes=archive.stat().st_size,
        notebook_uuid=owned['notebook_uuid'],endpoint=owned['endpoint'],original_science_unchanged=True))
    def call(code,label):
        outputs=runtime.execute_code(code,timeout=60);write(private/(label+'_OUTPUTS.json'),dict(outputs=outputs))
        if any(x.get('output_type')=='error' for x in outputs):raise RuntimeError(label+' returned remote error; private output retained')
    try:
        write(run/'INIT_DISPATCH_INTENT.json',dict(endpoint=owned['endpoint'],epoch=time.time()))
        call('from pathlib import Path\nassert not Path('+repr(base)+').exists()\nPath('+repr(str(Path(token_path).parent).replace('\\','/'))+').mkdir(parents=True,exist_ok=True,mode=0o700)\n','PRIVATE_DIRECTORY')
        client.upload(b['access_path'],token_path);client.download(token_path,str(private/'ACCESS_READBACK.json'))
        if sha(private/'ACCESS_READBACK.json')!=sha(b['access_path']):raise ValueError('Can private access roundtrip differs')
        client.upload(str(archive),remote_bundle);client.download(remote_bundle,str(private/'SOURCE_READBACK.tar.gz'))
        if sha(private/'SOURCE_READBACK.tar.gz')!=sha(archive):raise ValueError('Can source archive roundtrip differs')
        template=(ROOT/packet['cold_template']['path']).read_text()
        code=('REMOTE='+repr(base)+'\nBUNDLE_REMOTE='+repr(remote_bundle)+'\nBUNDLE_HASH='+repr(sha(archive))+'\nANCHOR='+repr(anchor)+'\n'+template+
            '\nwith (b/"HOST_REMOTE_IDENTITY.json").open("x") as f:json.dump(dict(notebook_uuid='+repr(owned['notebook_uuid'])+',endpoint='+repr(owned['endpoint'])+',contract_sha256=ANCHOR,pid=child.pid,start_ticks=ticks,boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip()),f);f.flush();os.fsync(f.fileno())\n')
        write(run/'COMPUTE_DISPATCH_INTENT.json',dict(endpoint=owned['endpoint'],notebook_uuid=owned['notebook_uuid'],native_contract_sha256=anchor,epoch=time.time(),native_replay=False))
        try:call(code,'CAN_SUPERVISOR_DISPATCH')
        except Exception as exc:write(run/'DISPATCH_OUTCOME_UNKNOWN.json',dict(error_type=type(exc).__name__,reexec=False,epoch=time.time()))
        number=0
        while True:
            if (run/'STOP').exists() or (run/'guard/GUARD_STOP_REQUEST.json').exists():raise RuntimeError('Original owner STOP/credential guard')
            if time.time()+300>=read(b['access_path'])['expires_at_epoch']:raise RuntimeError('Actual Can credential expiry; preserve partial UNKNOWN')
            number+=1;seen={};unavailable=[]
            for name in ('HOST_REMOTE_IDENTITY.json','SUPERVISOR_RESULT.json','OWNER_EXIT.json','PERSISTENCE_RESULT.json','final_DRIVE_RECEIPT.json','native_EXIT.json','small_final_LOCAL_EVIDENCE.json'):
                try:
                    target=private/('OBS_'+str(number)+'_'+name);client.download(base+'/'+name,str(target));seen[name]=read(target)
                except Exception as exc:unavailable.append(dict(name=name,error_type=type(exc).__name__))
            identity=seen.get('HOST_REMOTE_IDENTITY.json')
            if identity and any(identity.get(k)!=v for k,v in dict(notebook_uuid=owned['notebook_uuid'],endpoint=owned['endpoint'],contract_sha256=anchor).items()):
                unavailable.append(dict(name='HOST_REMOTE_IDENTITY',error_type='WrongScope'));seen={}
            write(run/('OBSERVATION_'+str(number)+'.json'),dict(files=seen,unavailable=unavailable,epoch=time.time(),worker_failure_inferred=False,control_action='NONE'))
            ended=seen.get('OWNER_EXIT.json')
            if (ended and ended.get('no_more_native') is True and ended.get('unfinished_children')==[]
                    and all(k in seen for k in ('small_final_LOCAL_EVIDENCE.json','PERSISTENCE_RESULT.json','final_DRIVE_RECEIPT.json','SUPERVISOR_RESULT.json','native_EXIT.json'))):
                compact=seen['small_final_LOCAL_EVIDENCE.json']
                target=private/'small_final.tar'
                admit(compact,target)
                try:client.download(base+'/small_final.tar',str(target))
                except Exception:
                    adapters.wait(10);continue
                if target.stat().st_size!=compact['bytes'] or sha(target)!=compact['sha256']:raise ValueError('Compact source hash differs')
                break
            try:
                if not any(v.endpoint==owned['endpoint'] for v in adapters.client.list_assignments()):raise LookupError('Can exact endpoint absent; preserve UNKNOWN, no replay')
            except LookupError:raise
            except Exception:pass
            adapters.wait(min(60,15+5*number))
        for name,value in seen.items():write(run/name,value)
        if (not identity or not identity.get('boot_id') or type(identity.get('start_ticks')) is not int
                or identity['start_ticks']<=0 or ended.get('pid')!=identity.get('pid')):
            raise ValueError('Exact remote Can boot/creation proof missing')
        if seen.get('PERSISTENCE_RESULT.json',{}).get('status')!='PROVIDER_FULL_READBACK_COMPLETE' or ended.get('final_sync') is not True:
            raise RuntimeError('Can final full raw persistence not confirmed')
        ref=seen['final_DRIVE_RECEIPT.json']
        if ref.get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK':raise ValueError('Can full provider tier differs')
        audit=verify_compact(target,compact,private/'compact_evidence',packet);write(run/'COMPACT_LEDGER_AUDIT.json',audit)
        if sha(private/'compact_evidence/NATIVE_CONTRACT.json')!=anchor:raise ValueError('Compact runtime contract differs')
        for name in ('OWNER_EXIT.json','SUPERVISOR_RESULT.json','native_EXIT.json','final_DRIVE_RECEIPT.json'):
            if read(private/'compact_evidence'/name)!=seen[name]:raise ValueError('Compact terminal receipt differs:'+name)
        # All required local terminal bytes are verified before the exact release.
        release_then_readback(b,run,provider,capture,adapters,ref)
        outcome=seen.get('SUPERVISOR_RESULT.json',{}).get('outcome',{});native=seen.get('native_EXIT.json',{})
        if (audit['reset_rows']!=16 or audit['control_rows']!=14 or set(audit['bound_signatures'])!={parent['qualified_c2_bound_signature']}
                or any(audit['confirmed'][k]!=v for k,v in packet['expected_success_counts'].items())):raise ValueError('Visual exact successful workload not confirmed')
        if (outcome.get('status')!='VISUAL_COMMAND_PREREQUISITE_QUALIFIED' or native.get('exit_code')!=0
                or native.get('timed_out') is not False or native.get('rss_guard_triggered') is not False
                or outcome.get('native_result',{}).get('status')!='VISUAL_COMMAND_PREREQUISITE_QUALIFIED'
                or outcome.get('native_result',{}).get('cleanup_errors')!=[]):
            raise RuntimeError('Original Can diagnostic failed/UNKNOWN; full evidence retained')
        observations=verify_observation_success(private/'compact_evidence',parent)
        visual=audit_visual_and_payloads(private/'compact_evidence',packet,parent)
        if outcome['native_result'].get('controls_completed')!=14 or outcome['native_result'].get('state_rgb_cases')!=6:raise ValueError('Visual native success counters differ')
        write(run/'CAN_ACCEPTANCE.json',dict(status='CAN_DIAGNOSTIC_HOST_PASS_RELEASE_PENDING',diagnostic_outcome=outcome,
            observation_audit=observations,visual_and_payload_audit=visual,qualified_training_episodes=0,
            full_raw_provider_SHA256=True,full_raw_locally_verified=False,compact_all_member_SHA256=True,ledger_audit=audit,
            actual_optimizer_updates=0,native_training=0,student='NOT_MEASURED',full_C1='UNQUALIFIED',
            artifact=ref,notebook_uuid=owned['notebook_uuid'],endpoint=owned['endpoint']))
    finally:runtime.stop()


class Plan:
    validate=staticmethod(validate);guard_identity=staticmethod(guard_identity);private_error=staticmethod(private_error);live_factory=Live
    execute=staticmethod(execute);acceptance_file='CAN_ACCEPTANCE.json';success_status='CAN_VISUAL_ACTION_PASS_RELEASED_FULL_READBACK'
    @staticmethod
    def observation(packet):return None
    @staticmethod
    def actual_updates(run):return 0 if (run/'OWNER_EXIT.json').is_file() else 'UNKNOWN_NO_CLOSED_RECEIPT'
