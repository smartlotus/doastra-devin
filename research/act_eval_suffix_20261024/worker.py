"""Qualification persistence and fixed384 execution using existing components.

This is the worker integration, not a cloud admission or model-input binding.
The host must supply validated models and preserve original directories on resume.
"""
from pathlib import Path
import uuid
from research.pusht_formal_eval_20261024.ledger import Ledger, digest, durable_new, read, file_sha
from .evaluate import evaluate
from research.pusht_formal_eval_20261024.qualify import qualify
from research.pusht_formal_eval_20261024.persistence import EpisodePublisher
from research.pusht_formal_eval_20261024.statistics import contrasts
from research.pusht_formal_act_20261024.portable_unit.provider_persistence import archive_files, TIER


def qualification_receipt(root, contract, decision, folder, models, publisher,
                          qualifier=qualify, *, continuation_id, deployment_identity):
    folder=Path(folder);directory=folder/'qualification'
    receipt=folder/'QUALIFICATION_PROVIDER.json'
    archive=folder/'QUALIFICATION.tar'
    intent=folder/'QUALIFICATION_UPLOAD_INTENT.json'
    if not continuation_id.startswith('act384-suffix-'):raise ValueError('Explicit successor qualification identity required')
    if set(deployment_identity)!={'notebook_uuid','boot_id'}:
        raise ValueError('Exact assignment and boot identity required')
    for value in deployment_identity.values():
        if str(uuid.UUID(value))!=value:raise ValueError('Canonical assignment and boot UUID required')
    generation='eval384-qualification-'+digest([contract,decision,continuation_id,deployment_identity])
    if receipt.exists():
        saved=read(receipt);result=read(directory/'RESULT.json')
        if (saved.get('deployment_identity')!=deployment_identity
                or saved['contract_sha256']!=digest(contract) or saved['decision_sha256']!=digest(decision)
                or result.get('status')!='FOUR_MODEL_NATIVE_PREFIX_PASS'
                or result.get('contract_sha256')!=digest(contract)
                or result.get('decision_sha256')!=digest(decision)):
            raise ValueError('Original qualification identity differs')
        actual={p.relative_to(directory).as_posix():file_sha(p) for p in directory.rglob('*') if p.is_file()}
        if actual!=saved['files']:raise ValueError('Saved qualification evidence changed')
        provider=saved['provider']
        if (provider.get('tier')!=TIER or not provider.get('file_id')
                or provider.get('sha256')!=file_sha(archive)
                or provider.get('bytes')!=archive.stat().st_size
                or provider.get('generation')!=generation):
            raise ValueError('Original qualification provider proof differs')
        return saved
    # Never repeat a native prefix or upload after an unknown previous attempt.
    if directory.exists() or intent.exists() or archive.exists():
        raise ValueError('Unresolved original qualification; explicit reconciliation required')
    journal=Path(publisher.store.private)/'uploads'/('mainline-'+generation+'.json')
    if journal.exists():raise ValueError('Original qualification journal requires reconciliation')
    result=qualifier(root,contract,decision,directory,models)
    if (result.get('status')!='FOUR_MODEL_NATIVE_PREFIX_PASS'
            or result.get('contract_sha256')!=digest(contract)
            or result.get('decision_sha256')!=digest(decision)):
        raise ValueError('Actual four-model prefix did not pass')
    files={p.relative_to(directory).as_posix():p for p in directory.rglob('*') if p.is_file()}
    if 'RESULT.json' not in files:raise ValueError('Actual qualification result absent')
    archive_files(archive,files)
    expected=dict(generation=generation,sha256=file_sha(archive),bytes=archive.stat().st_size)
    durable_new(intent,expected)
    if journal.exists():raise ValueError('Original qualification journal requires reconciliation')
    provider=publisher.publish(archive,generation)
    if (any(provider.get(k)!=v for k,v in expected.items())
            or provider.get('tier')!=TIER or not provider.get('file_id')):
        raise ValueError('Qualification provider full readback unconfirmed')
    saved=dict(contract_sha256=digest(contract),decision_sha256=digest(decision),deployment_identity=deployment_identity,
               files={k:file_sha(p) for k,p in files.items()},provider=provider)
    durable_new(receipt,saved)
    return saved


def execute_loaded(root,contract,decision,folder,models,native_factory,publisher,
                   *,ledger_factory,deployment_identity,before_unit=None,qualifier=qualify,evaluator=evaluate):
    """Resume only committed units; unknown OPEN or qualification blocks replay."""
    folder=Path(folder);ledger=ledger_factory(folder/'evaluation',contract)
    attempt=folder/'attempts'/uuid.uuid4().hex
    durable_new(attempt/'OPEN.json',dict(contract_sha256=digest(contract)))
    try:
        if (folder/'STOP').exists():
            result=dict(status='PAUSED_BEFORE_WORK',summary=ledger.summary())
        else:
            # Reject prior unknown work before even repeating model/native qualification.
            ledger.next_unit()
            try:
                if before_unit is not None:before_unit(dict(stage='qualification'))
            except ScopedWorkerStop:
                result=dict(status='PAUSED_BEFORE_WORK',summary=ledger.summary())
                durable_new(attempt/'RESULT.json',result)
                return result
            if (folder/'STOP').exists():
                result=dict(status='PAUSED_BEFORE_WORK',summary=ledger.summary())
            else:
                qualification_receipt(root,contract,decision,folder,models,publisher,qualifier,
                    continuation_id=ledger.continuation_id,deployment_identity=deployment_identity)
                episodes=EpisodePublisher(ledger.folder,contract,publisher)
                def prepare(unit):
                    if (folder/'STOP').exists():
                        raise ScopedWorkerStop()
                    if before_unit is not None:before_unit(unit)
                    if (folder/'STOP').exists():raise ScopedWorkerStop()
                try:
                    evaluator(contract,ledger.folder,models,native_factory,
                              episodes.publish_unit,episodes.publish_open,before_unit=prepare,ledger_factory=ledger_factory)
                except ScopedWorkerStop:
                    pass  # No OPEN was created for the stopped unit.
                summary=ledger.summary();counts=summary['counts']
                complete=not counts['NOT_RUN'] and not counts['UNKNOWN_OPEN_NO_REPLAY']
                suffix_complete=not counts['NOT_RUN'] and counts['UNKNOWN_OPEN_NO_REPLAY']==1
                result=dict(status='SUFFIX383_COMPLETE_WITH_HISTORICAL_UNKNOWN' if suffix_complete else 'PAUSED_AT_EPISODE_BOUNDARY',summary=summary)
                if complete and not counts['INVALID_INITIAL']:
                    rows=[read(ledger.directory(unit)/'COMMIT.json')['row'] for unit in ledger.units]
                    result['statistics']=contrasts(rows)
                else:result['statistics_withheld']='Incomplete or invalid384 denominator'
        durable_new(attempt/'RESULT.json',result)
        return result
    except BaseException as error:
        durable_new(attempt/'ERROR.json',dict(error_type=type(error).__name__,summary=ledger.summary(),
                    original_qualification_requires_reconciliation=(folder/'qualification').exists()
                    and not (folder/'QUALIFICATION_PROVIDER.json').exists()))
        raise


class ScopedWorkerStop(Exception):
    """STOP observed before a new episode OPEN; no native work has begun."""
