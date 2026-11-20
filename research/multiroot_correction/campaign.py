"""One bounded worker; every admitted phase follows the same fixed contract."""
from research.skill_recovery import common
from . import config,data,acquisition,expert,features,training,evaluation,codec
from .runtime import Ledger,Paused,Exhausted,state
from .storage import StorageLow


def stages(c,ledger):
    seal=acquisition.collect_sources(c,ledger)
    gate=expert.collect(c,ledger,seal)
    ledger.boundary()
    if not gate['admitted']:
        return dict(reading=gate['reading'],corrective_gate=gate,development_signal=False,
            training_models=0,evaluation_episodes=0)
    pool=acquisition.development_pool(c,ledger)
    if pool['status']!='COMPLETE':
        return dict(reading=pool['status'],corrective_gate=gate,development_signal=False,
            training_models=0,evaluation_episodes=0)
    # Generate all model-blind states before spending the training budget.
    correction=features.extract(c,ledger,gate)
    endpoints=training.train_all(c,ledger,correction)
    measured=evaluation.run(c,ledger,endpoints,pool)
    return dict(reading=measured['reading'],corrective_gate=gate,development_signal=measured['development_signal'],
        training_models=len(endpoints),evaluation_episodes=measured['episodes'],evaluation=measured)


def execute(c):
    config.validate(c,execution=True);run=config.ROOT/c['run']
    manifest=dict(task='multiroot-corrective-calibration',contract_digest=c['digest'])
    if common.read_json(run/'MANIFEST.json')!=manifest:raise ValueError('exact dispatched run identity required')
    if (run/'RESULT.json').exists():raise ValueError('closed campaign retained')
    with common.worker_session(run,stage='multi-root corrective calibration',device='cuda:0'):
        if 'storage' in c:codec.anchor(run,c,force=True)
        ledger=Ledger(run,c)
        try:
            data.reconcile_live_index(ledger);ledger.reconcile();ledger.boundary()
            state(run,'RUNNING',c)
            result=stages(c,ledger)
            config.validate(c,execution=True);ledger.boundary()
            # Technical saved-evidence audit is distinct from scientific review.
            from .audit import inspect
            evidence=inspect(c,run,result,ledger.state)
            common.write_json(run/'SAVED_AUDIT.json',evidence)
            ledger.boundary();ledger.close()
            common.write_json(run/'RESULT.json',dict(status='COMPLETE',contract_digest=c['digest'],**result,
                dataset_admitted=False,method_validity_established=False,independent_confirmation=False,
                scientific_scope=c['scope'],budget=ledger.state))
            state(run,'COMPLETE',c,reading=result['reading'])
        except (Paused,Exhausted,StorageLow) as exc:
            status='PAUSED' if isinstance(exc,(Paused,StorageLow)) else 'BUDGET_EXHAUSTED'
            state(run,status,c,reason=str(exc))
            common.write_json(run/('PAUSE_REQUEST.json' if status=='PAUSED' else 'BUDGET_EXHAUSTED.json'),
                dict(contract_digest=c['digest'],reason=str(exc),source='STORAGE_SAFETY' if isinstance(exc,StorageLow) else 'EXISTING_CONTROL'))
        except BaseException as exc:
            state(run,'FAILED_TECHNICAL',c,reason=str(exc));raise
        finally:
            if ledger.state['session_open']:ledger.close()
