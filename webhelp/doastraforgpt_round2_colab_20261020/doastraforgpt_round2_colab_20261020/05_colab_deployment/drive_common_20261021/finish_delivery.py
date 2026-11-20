"""Save delivery evidence and back up exact public tools; never issue launch grants."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import uuid

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = next(p for p in BASE.parents if (p / '.git').exists())
def sha(data):
    return hashlib.sha256(data).hexdigest()
def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf8')

def finalize():
    now = datetime.now(timezone.utc).isoformat()
    test = subprocess.run([sys.executable, '-B', '-m', 'unittest', 'test_shared_drive', '-v'], cwd=HERE, capture_output=True, text=True)
    if test.returncode:
        raise RuntimeError(test.stderr)
    sources = {p.name:sha(p.read_bytes()) for p in HERE.glob('*.py')}
    write(HERE/'VERIFICATION.json', dict(observed_at_utc=now, offline_exit=test.returncode, output=test.stdout+test.stderr, source_sha256=sources, actual_adapter_mount_tested=False, vm_allocations=0, native_calls=0, full_training_restore_tested=False))
    admission=json.loads((HERE/'STORAGE_ADMISSION.json').read_text(encoding='utf8'))
    evidence={}
    for name, expected in admission['receipt_sha256'].items():
        path=ROOT/'reports/branch3_can_r2_20261020/c1_prerequisite_c_v2'/name
        actual=sha(path.read_bytes())
        assert actual==expected, name
        evidence[path.relative_to(ROOT).as_posix()]=actual
    release=ROOT/'reports/branch3_can_r2_20261020/c1_prerequisite_c_v2/POST_RELEASE_INVENTORY.json'
    assert json.loads(release.read_text())['exit_code']==0
    evidence[release.relative_to(ROOT).as_posix()]=sha(release.read_bytes())
    write(HERE/'SOURCE_AUDIT.json', dict(observed_at_utc=now, installed_cli_version='0.7.4', upstream_outer_seconds=600, emitted_mount_explicit_timeout=False, HTTP400_cause='UNKNOWN', storage_receipt_sha256=evidence, offline_checks=10, provider_alternative='403_SERVICE_DISABLED_accessNotConfigured', no_installed_environment_edit=True, no_new_scopes=True, no_public_VM_allocations=True, launch_grant_issued=False))
    indexpath=BASE/'observations/CLOUD_PUSH_20261021_RESOURCE_INDEX.json'
    index=json.loads(indexpath.read_text(encoding='utf8'))
    # Observations only: reservations/admission states remain byte-value unchanged.
    reservations=json.dumps(index['reservations'],sort_keys=True)
    index['latest_observation_only']={'at_utc':'2026-10-21T05:39:00Z', 'sessions_exit':0, 'active_assignments':0, 'balance_cu':194.97, 'account_rate_cu_hour':0, 'Can_release_receipt':release.relative_to(ROOT).as_posix(), 'Can_endpoint_absence_confirmed':True, 'render_worker_active':False, 'B1_grant_write_host_rejected':True, 'launch_grant_issued':False, 'restriction_evidence':(HERE/'HOST_POLICY_BLOCK.json').relative_to(ROOT).as_posix(), 'historical_fields_above_are_not_current_allocation':True}
    index['updated_at_utc']=now
    index['next']='Deliver verified shared tools; retain conditional reservations. Host-rejected B1 grant is not retried or replaced. Original owners control all launches after normal host resolution.'
    assert reservations==json.dumps(index['reservations'],sort_keys=True)
    write(indexpath,index)
    ops=ROOT/'.ops/PROJECT.md'
    original=ops.read_bytes()
    marker=b'## Colab round2 deployment ('
    start=original.index(marker)
    end=original.find(b'\n## ',start+len(marker))
    if end<0:end=len(original)
    section=original[start:end]
    note=(f'\n\n**Public cloud push update {now}:** Verified direct human authority in workflow01a1599d, message01a15cd6-1fb0-77c2-a419-3e46373c8b64: new20CU/no purchase. Plan plans/cloud_push_20261021/EXECUTION_PLAN.md, baseline195.00; slices public2/mainline5/B1+B2joint7/Can2/Smol3/closeout1. Sole public coordinator is this chat; historical budgets/UNKNOWN preserved. D/observations/CLOUD_PUSH_20261021_RESOURCE_INDEX.json maps owner ledgers only. Latest actual sessions/usage05:39Z:0VM/194.97CU/0CUh; account decrease0.03CU is shared, not exact perVM fee. Can current endpoint released and native continuation SIGSEGV closed; no replay. New B1 frozen firstroot944000 contract71df9122c0500dbac903bf24ac44619266131fd3235be7e0b21d7b1ed5db06b7 awaits launch admission; old101 are historical, freshLinux120 is separate. Mainline and Smol also not launched.\n\nD/drive_common_20261021/: actual Can52B Drive write/readback + freshVM environment restore receipts verified; MuJoCo3.6.0 is not B1/mainline3.3.7 qualification. Process-local mount adapter10offlinechecksPASS, actual adapter mount NOT_RUN; HTTP400causeUNKNOWN. Existing-scope DriveAPI returned403SERVICE_DISABLED; no write/scopes/browser/VM created. Host rejected attempted B1 grant write before execution: blocked by policy, no specific reason. HOST_POLICY_BLOCK.json is nonexecutable evidence, not permission; do not retry equivalent action via another tool or rent on its basis. User20CU authority remains; resolve host action restriction before normal reviewed reentry. Independent source/evidence delivery and backup remain authorized. NoGBlocalcopies/cleanup/other-ownercontrol. Every15min reporting continues via existing colab heartbeat; no new observer.\n').encode('utf8')
    # Replace own previous public-cloud update if this helper is rerun; never append duplicates.
    position=section.find(b'\n\n**Public cloud push update ')
    if position>=0:section=section[:position]
    section=section.rstrip()+note+b'\n'
    assert ops.read_bytes()==original, 'Concurrent handoff change: re-read before writing'
    ops.write_bytes(original[:start]+section+original[end:])
    (BASE/'HANDOFF_SECTION.md').write_bytes(section)
    return now

def backup(now):
    spec=importlib.util.spec_from_file_location('existing_backup',BASE/'backup_checkpoint.py')
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    git,command=mod.git,mod.command
    assert git('remote','get-url','origin')=='https://github.com/smartlotus/doastraforgpt.git'
    assert json.loads(command('gh','repo','view','smartlotus/doastraforgpt','--json','isPrivate'))['isPrivate']
    head=git('rev-parse','HEAD')
    shared_index=Path(git('rev-parse','--git-path','index'))
    if not shared_index.is_absolute():shared_index=ROOT/shared_index
    before=sha(shared_index.read_bytes())
    branch=mod.BRANCH
    parent=git('ls-remote','origin','refs/heads/'+branch).split()[0]
    paths=[p for p in HERE.iterdir() if p.is_file() and p.suffix in ('.py','.md','.json') and p.name!='BACKUP.json']
    original_command=HERE/'ORIGINAL_REJECTED_COMMAND.txt'
    if original_command.exists():paths.append(original_command)
    transport_dir=BASE/'drive_transport_20261021'
    if transport_dir.exists():
        paths.extend(p for p in transport_dir.iterdir() if p.is_file() and p.suffix in ('.py','.ps1','.md','.json') and p.name!='BACKUP.json')
        paths.extend((transport_dir/'qualification').glob('*/T0_RESULT.json'))
        paths.extend((transport_dir/'qualification').glob('*/namespace-*.json'))
        paths.extend((transport_dir/'qualification').glob('*/*-resolve.json'))
        paths.extend(p for p in (transport_dir/'qualification').glob('*/probe.bin') if p.stat().st_size<=4096)
        paths.extend((transport_dir/'resource_tickets').glob('*.json'))
    paths.extend((BASE/'observations/B1_API_FIRST_VM_20261021').glob('*.json'))
    paths.extend((BASE/'observations').glob('CAN_C[23]_*_20261021.json'))
    for name in ('PARALLEL_POLICY_HUMAN_VERIFICATION_20261021.json',
                 'AUTOMATION_PARALLEL_POLICY_READBACK_20261021.json',
                 'PUBLIC_PATH_RESTORATION_AND_B1_V3_20261021.json',
                 'M2_PROVIDER_CAPACITY_20261021.json',
                 'M2_COLLECT_ADMISSION_20261021.json',
                 'M2_RUNTIME_BINDING_20261021.json',
                 'CAN_C4_ADMISSION_20261021.json',
                 'CAN_C4_ENTRY_R1_ADMISSION_20261021.json',
                 'M2_FIRST_ATTEMPT_CLOSEOUT_20261021.json',
                 'B2_CONTINUATION_34_FINAL_20261021.json',
                 'B1_CONT100MIN_R1_ADMISSION_20261021.json',
                 'B1_CONT100MIN_R1_CLOSEOUT_20261021.json',
                 'SMOL_G1_PROVIDER_CAPACITY_20261021.json',
                 'SMOL_G1_L4_ADMISSION_20261021.json',
                 'SMOL_G1_EXISTING_RUNTIME_CONTINUATION_20261021.json',
                 'CAN_C4_ENTRY_R1_CLOSEOUT_20261021.json',
                 'M2_R1_ACCOUNT_RATE_RESERVATION_20261021.json',
                 'M2_R1_BUDGET_R2_ADMISSION_20261021.json',
                 'M2_R3_SHORT_WINDOW_ADMISSION_20261021.json',
                 'UNKNOWN_CPU_RAW_INVENTORY_IDENTITY_20261021.json',
                 'CAN_RESET_COMPONENT_R1_ADMISSION_20261021.json',
                 'T1_INTERFACE_DIAGNOSIS_20261021.json',
                 'B1_T1_KERNEL_FREE_QUAL_R1_ADMISSION_20261021.json',
                 'B1_T1_KERNEL_FREE_QUAL_R1_CLOSEOUT_20261021.json',
                 'B1_KERNEL_FREE_T1_INTERFACE_REVIEW_20261021.json',
                 'B1_CONFIRM_READ_R2_INTERFACE_REVIEW_20261021.json',
                 'CAN_PUBLICATION_EVIDENCE_R2_ADMISSION_20261021.json',
                 'CAN_PUBLICATION_EVIDENCE_R2_RUNTIME_BINDING_20261021.json',
                 'CAN_PUBLICATION_EVIDENCE_R2_CLOSEOUT_20261021.json',
                 'SMOL_G1_STRICT_LOAD_DIAGNOSIS_20261021.json',
                 'SMOL_STRICT_LOAD_R1_RUNTIME_BINDING_20261021.json',
                 'SMOL_STRICT_LOAD_R1_CLOSEOUT_20261021.json',
                 'B1_T1_CONFIRM_R2_QUAL_CLOSEOUT_20261021.json',
                 'COORDINATION_MONITOR_20261021_1335.json',
                 'COORDINATION_MONITOR_20261021_1400.json',
                 'COORDINATION_HEARTBEAT_20261021_1048.json'):
        path = BASE / 'observations' / name
        if path.is_file():
            paths.append(path)
    transport_revision=ROOT/'plans/cloud_push_20261021/TRANSPORT_AND_ISOLATION_REVISION.md'
    if transport_revision.exists():paths.append(transport_revision)
    paths += [BASE/'HANDOFF_SECTION.md', BASE/'observations/CLOUD_PUSH_20261021_RESOURCE_INDEX.json']
    entries={p.relative_to(ROOT).as_posix():p.read_bytes() for p in paths}
    # Retain identical allowlisted files through the verified parent tree.
    # The size cap applies to new bytes; no historical evidence is removed.
    retained_tickets={}
    retained_entries={}
    for path in tuple(entries):
        fields=git('ls-tree',parent,'--',path).split(None,3)
        if len(fields)==4 and fields[:2]==['100644','blob'] and fields[2]==git('hash-object','--stdin',data=entries[path]):
            retained_entries[path]={'blob':fields[2], 'sha256':sha(entries.pop(path))}
            if '/drive_transport_20261021/resource_tickets/' in path:
                retained_tickets[path]=retained_entries[path]
    assert sum(map(len,entries.values()))<256*1024
    parent_ops=command('git','show',parent+':.ops/PROJECT.md')
    marker=b'## Colab round2 deployment ('
    start=parent_ops.index(marker)
    end=parent_ops.find(b'\n## ',start+len(marker))
    if end<0:end=len(parent_ops)
    own=(BASE/'HANDOFF_SECTION.md').read_bytes()
    entries['.ops/PROJECT.md']=parent_ops[:start]+own.rstrip()+b'\n\n'+parent_ops[end:].lstrip(b'\r\n')
    temp=ROOT/'.runtime'/('drive_common_backup_'+uuid.uuid4().hex)
    env=dict(os.environ,GIT_INDEX_FILE=str(temp))
    try:
        git('read-tree',parent,env=env)
        for path,data in entries.items():
            blob=git('hash-object','-w','--stdin',data=data)
            git('update-index','--add','--cacheinfo','100644,'+blob+','+path,env=env)
        commit=git('commit-tree',git('write-tree',env=env),'-p',parent,data=b'Deliver bounded Drive tools and verified storage evidence; record host rejection\n')
        assert set(git('diff-tree','--no-commit-id','--name-only','-r',commit).splitlines())<=set(entries)
        for path,data in entries.items():assert command('git','show',commit+':'+path)==data
        for path,value in retained_entries.items():assert git('rev-parse',commit+':'+path)==value['blob']
        assert git('rev-parse','HEAD')==head and sha(shared_index.read_bytes())==before
        assert mod.own_handoff_section((ROOT/'.ops/PROJECT.md').read_bytes()).decode('utf8').rstrip().splitlines()==own.decode('utf8').rstrip().splitlines()
        git('push','origin',commit+':refs/heads/'+branch)
        remote=git('ls-remote','origin','refs/heads/'+branch).split()[0]
        assert remote==commit
        assert git('rev-parse','HEAD')==head and sha(shared_index.read_bytes())==before
        # Another owner can normalize shared PROJECT line endings while saving
        # their section. Reject textual changes to ours, allow CRLF-only drift.
        actual_own=mod.own_handoff_section((ROOT/'.ops/PROJECT.md').read_bytes()).decode('utf8').rstrip().splitlines()
        assert actual_own==own.decode('utf8').rstrip().splitlines()
        write(HERE/'BACKUP.json',dict(at_utc=now, status='VERIFIED_PRIVATE_EXACT_CHECKPOINT', commit=commit, remote_sha=remote, branch=branch, parent=parent, shared_head=head, shared_index_unchanged=True, own_handoff_text_unchanged=True, shared_handoff_newlines_may_differ=True, files_sha256={p:sha(v) for p,v in entries.items()}, historical_tickets_retained_from_parent={p:v['sha256'] for p,v in retained_tickets.items()}, unchanged_allowed_files_retained_from_parent={p:v['sha256'] for p,v in retained_entries.items()}, new_allowlisted_bytes=sum(map(len,entries.values())), full_experiment_backup=False, launch_grant_issued=False))
        print(json.dumps({'commit':commit,'remote_sha':remote,'files':len(entries),'shared_index_unchanged':True}))
    finally:
        temp.unlink(missing_ok=True)

if __name__=='__main__':
    backup(finalize())
