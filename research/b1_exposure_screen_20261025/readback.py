"""Independent qualification archive audit; no extraction, imports or model calls."""
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import tarfile
from .worker import SCHEDULE_SHA


def read_archive(archive,receipt):
    archive=Path(archive)
    with archive.open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
    if actual!=receipt['sha256'] or archive.stat().st_size!=receipt['bytes']:
        raise ValueError('Provider archive bytes differ')
    observed={};documents={}
    with tarfile.open(archive) as t:
        for member in t:
            name=member.name;rel=PurePosixPath(name)
            if (not member.isfile() or rel.is_absolute() or '..' in rel.parts or ':' in name
                    or '\\' in name or name in observed or rel.as_posix()!=name):
                raise ValueError('Unsafe or repeated archive member')
            with t.extractfile(member) as f:observed[name]=hashlib.file_digest(f,'sha256').hexdigest()
            if name.endswith('.json'):
                if member.size>1024**2:raise ValueError('Oversize JSON evidence')
                documents[name]=json.load(t.extractfile(member))
    if observed!=receipt['members']:raise ValueError('Archive member inventory/hash differs')
    return observed,documents


def audit_documents(documents,expected_anchor,expected_target):
    supervisor=documents['SUPERVISOR_INTENT.json']
    if (supervisor['seconds'],supervisor['shutdown_grace'],supervisor['automatic_replay'])!=(180,30,False):
        raise ValueError('Qualification supervisor budget differs')
    keys=('restore_attempts','update_attempts','probe_attempts')
    for name,expected in [('RESTORE_STARTED',(1,0,0)),('PROBE0_STARTED',(1,0,1)),
                          ('UPDATE_STARTED',(1,1,1)),('PROBE1_STARTED',(1,1,2))]:
        row=documents.get('result/'+name+'.json',{})
        if tuple(row.get(k) for k in keys)!=expected:
            raise ValueError('Operation-start counters differ: '+name)
    exit=documents['CHILD_EXIT.json'];intent=documents['result/INTENT.json']
    terminal=documents['result/TERMINAL.json'];initial=documents['result/INITIAL.json']
    if (exit['returncode']!=0 or exit['timed_out'] or exit['forced_kill']):
        raise ValueError('Child did not complete normally')
    if (intent['scope'],intent['policy_construction_cap'],intent['optimizer_update_cap'],
        intent['anchor_prediction_cap'],intent['native_calls'],intent['automatic_replay'])!=(
        'B1_EXPOSURE_BACKEND_QUAL001',1,1,2,0,False):raise ValueError('Qualification scope differs')
    if (terminal['status'],terminal['restore_attempts'],terminal['update_attempts'],terminal['probe_attempts'])!=(
        'GPU_BACKEND_QUALIFIED_NOT_SCREEN_RESULT',1,1,2):raise ValueError('Incomplete qualification operations')
    if set(initial)!={'model','optimizer','rng'} or initial!=terminal['restored']:
        raise ValueError('Same-instance full-state restoration not proven')
    if any(len(v)!=64 or any(c not in '0123456789abcdef' for c in v) for v in initial.values()):
        raise ValueError('Malformed restoration fingerprint')
    runtime=terminal['runtime']
    if runtime['cuda']!='12.8' or runtime['versions']!={'torch':'2.10.0+cu128','torchvision':'0.25.0+cu128','lerobot':'0.4.4'}:
        raise ValueError('Runtime qualification differs')
    loss=documents['result/UPDATE_RETURNED.json']['loss']
    if not math.isfinite(loss):raise ValueError('Nonfinite update result')
    for name in ('PROBE0','PROBE1'):
        row=documents['result/'+name+'.json']
        if row['anchor']!=expected_anchor or row['target']!=expected_target:
            raise ValueError('Probe target or anchor differs from frozen training input')
        if len(row['prediction'])!=4 or not all(math.isfinite(x) for x in row['prediction']):
            raise ValueError('Nonfinite/malformed prediction')
    return {'status':'QUALIFICATION_EVIDENCE_PASS_NOT_SCIENTIFIC_RESULT','policy_constructions':1,
            'optimizer_updates':1,'anchor_predictions':2,'native_calls':0,
            'full_state_restoration_verified':True,'formal_screen_executed':False}


def audit(root,schedule_path,expected_target,provider):
    from .provider_readback import REF, NOTEBOOK_SHA
    root=Path(root);raw=Path(schedule_path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=SCHEDULE_SHA:raise ValueError('Frozen diagnostic schedule required')
    if (provider.get('kernel_id'),provider.get('version'),provider.get('ref'),provider.get('status'),
        provider.get('notebook_sha256'),provider.get('source_verified'))!=(140703214,1,REF,'COMPLETE',NOTEBOOK_SHA,True):
        raise ValueError('Verified frozen provider identity and terminal COMPLETE required')
    receipt=json.loads((root/'ARCHIVE.json').read_text())
    observed,documents=read_archive(root/'RESULTS.tar',receipt)
    if 'result/QUAL_UPDATED.pt' not in observed:raise ValueError('Qualification checkpoint missing')
    for name in ('RESTORE_STARTED','PROBE0_STARTED','UPDATE_STARTED','PROBE1_STARTED'):
        if 'result/'+name+'.json' not in observed:raise ValueError('Operation-start receipt missing')
    if any('PARTIAL' in name for name in observed):raise ValueError('Partial evidence cannot qualify')
    result=audit_documents(documents,json.loads(raw)['anchors'][0],expected_target)
    result.update(archive_sha256=receipt['sha256'],archive_bytes=receipt['bytes'],member_count=len(observed),
                  provider_terminal_status=provider['status'],provider_identity=provider)
    return result
