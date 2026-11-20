"""Recompute formal36 results from independently downloaded provider archive bytes."""
from pathlib import Path
import hashlib
import shutil
import tarfile
from research.act_time_20261021.formal_contract import read,file_sha
from research.act_time_20261021.formal_audit import audit
from research.act_time_20261021.formal_host import verify_final
from .expected_contract import encode


def inspect(archive,destination,final,ended,expected,expected_contract):
    archive=Path(archive);destination=Path(destination).resolve();ref=final['artifact']
    if archive.stat().st_size!=ref['bytes'] or file_sha(archive)!=ref['sha256']:
        raise ValueError('Independent provider result bytes differ')
    if destination.exists():raise FileExistsError('Preserve original archive audit')
    with tarfile.open(archive) as tf:
        members=tf.getmembers();names=[m.name for m in members]
        if len(names)!=len(set(names)) or len(names)>10000 or sum(m.size for m in members)>256*1024**2:
            raise ValueError('Duplicate or excessive formal evidence members')
        for m in members:
            p=Path(m.name)
            if (not m.isfile() or p.is_absolute() or '..' in p.parts or 'private' in p.parts
                    or ':' in m.name or '\\' in m.name):
                raise ValueError('Unsafe formal evidence member')
            (destination/p).resolve().relative_to(destination)
        if 'CONTRACT.json' not in names:raise ValueError('Original scientific ledger contract missing')
        contract=__import__('json').loads(tf.extractfile('CONTRACT.json').read())
        if (len(encode(contract))!=expected_contract['bytes']
                or hashlib.sha256(encode(contract)).hexdigest()!=expected_contract['sha256']):
            raise ValueError('Actual scientific contract differs from predicted restored bytes')
        paused=final.get('status')=='PAUSED_AT_UNIT_BOUNDARY'
        if paused:
            if (any(item.get(k)!=v for item in (final,ended) for k,v in expected.items())
                    or ended.get('exit_code')!=0 or ended.get('stdout_closed') is not True
                    or final.get('actual_optimizer_updates')!=0
                    or ref.get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK'):
                raise ValueError('Paused archive lacks exact owner, normal exit or provider identity')
        else:
            verify_final(final,ended,contract,expected)
        destination.mkdir()
        for m in members:
            p=destination/m.name;p.parent.mkdir(parents=True,exist_ok=True)
            with p.open('xb') as out:shutil.copyfileobj(tf.extractfile(m),out)
    # CONTRACT must preexist: audit cannot manufacture a missing run identity.
    actual=audit(destination,contract)
    if paused:
        local=read(destination/'attempts/attempt001/LOCAL_RESULT.json')
        if (local.get('status')!='PAUSED_AT_UNIT_BOUNDARY'
                or local.get('actual_optimizer_updates')!=0
                or any(final.get(k)!=v for k,v in local.items())):
            raise ValueError('Original archived pause result differs from external final')
        summary=final.get('ledger',final.get('audit'))
        required={'contract_sha256','denominator','independent_roots','rows','counts'}
        if (not isinstance(summary,dict) or not required<=summary.keys()
                or any(actual.get(k)!=v for k,v in summary.items())
                or actual['denominator']!=36 or actual['independent_sample_size']!=6
                or actual['counts']['UNKNOWN_OPEN_NO_REPLAY']!=0
                or actual['counts']['NOT_RUN']==0):
            raise ValueError('Pause is not a verified incomplete closed-unit boundary')
    elif actual!=final['audit'] or actual['scientific_complete'] is not True:
        raise ValueError('Independent raw trajectory audit differs')
    qualification_path=destination/'attempts/attempt001/qualification/RESULT.json'
    if qualification_path.exists():
        qualification=read(qualification_path)
        if (qualification.get('status')!='FORMAL_NATIVE_CALLER_PREFIX_PASS'
                or any(qualification.get(k)!=v for k,v in final.get('qualification',{}).items())):
            raise ValueError('Original qualification result differs from final summary')
        if file_sha(destination/'attempts/attempt001/qualification/native/RESULT.json')!=qualification['source_result_sha256']:
            raise ValueError('Qualification native evidence bytes differ')
    elif not paused or actual['counts']['NOT_RUN']!=36:
        raise ValueError('Executed units require original qualification evidence')
    else:
        attempt=destination/'attempts/attempt001'
        if ((attempt/'QUALIFICATION_OPEN.json').exists()
                or any(attempt.glob('qualification/**/OPEN.json'))
                or any(p.stat().st_size for p in attempt.rglob('*EVENTS.jsonl'))
                or any(final.get('model_counts',{}).values())):
            raise ValueError('Unqualified pause has an opened qualification or model calls')
    status=('FORMAL36_PAUSED_RAW_AUDIT_PASS_RELEASE_NOT_CONFIRMED' if paused else
            'FORMAL36_INDEPENDENT_RAW_AUDIT_PASS_RELEASE_NOT_CONFIRMED')
    return dict(status=status,
                audit=actual,artifact=ref,contract_sha256=expected_contract['sha256'])
