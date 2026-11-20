"""Load only after inheritance/preflight; preserve384 and two UNKNOWNs on every exit."""
from pathlib import Path
from research.pusht_formal_eval_20261024.ledger import digest, read, durable_new
from research.act_continuation_20261027.recovery351.adapter import preload
from research.act_continuation_20261027.recovery351.evidence import require


class StopBeforeUnit(RuntimeError):
    pass


def execute(root, scope, output, hooks, *, runtime=None):
    """Hooks are production primitives or explicitly CPU-only test doubles."""
    output = Path(output).resolve()
    output.relative_to(Path(root).resolve())
    require(scope['cpu_only'] is hooks.cpu_only, 'CPU fixtures cannot enter production hooks')
    models = {}
    ledger = None
    inherited_native = {}
    error = None
    terminal = None
    output.mkdir(parents=True, exist_ok=True)
    durable_new(output / 'WORKER_OPEN.json', dict(scope_sha256=digest(scope)))
    try:
        # No Publisher construction, model load or native work precedes this.
        ledger, factory = preload(root, scope, output / 'evaluation', runtime=runtime)
        inherited_native = dict(ledger.native_units)
        durable_new(output / 'PRELOAD.json', dict(summary=ledger.summary(),
                    inheritance=scope['inheritance'], scientific_calls=0))
        def before(unit):
            if (output / 'STOP').exists() or (output / 'evaluation/STOP').exists():
                raise StopBeforeUnit()
            hooks.before(unit)
        before(dict(stage='setup'))
        contract = ledger.evidence.value['contract']
        decision = ledger.evidence.value['decision']
        hooks.setup(root, output)
        for name in decision['model_order']:
            before(dict(stage='model_load', model_id=name))
            models[name] = hooks.load(name)
        before(dict(stage='qualification'))
        durable_new(output / 'QUALIFICATION_BUDGET.json', dict(
            scope_sha256=digest(scope), already_spent_queries=12, new_query_cap=4,
            native_fixture_seconds=180, deployment_identity=scope.get('deployment_identity'),
            cumulative_queries_before=scope['native_persistence_revision']['qualification_queries_before']))
        hooks.qualify(root, contract, decision, output, models, scope)
        before(dict(stage='evaluation'))
        hooks.evaluate(contract, output / 'evaluation', models, factory, before)
        summary = ledger.summary()
        counts = summary['counts']
        require(counts['UNKNOWN_OPEN_NO_REPLAY'] == 2, 'New UNKNOWN remains unresolved')
        status = ('RECOVERY351_COMPLETE_WITH_TWO_UNKNOWN' if counts['NOT_RUN'] == 0
                  else 'PAUSED_AT_EPISODE_BOUNDARY')
    except StopBeforeUnit:
        status = 'PAUSED_AT_EPISODE_BOUNDARY' if ledger else 'PAUSED_BEFORE_PRELOAD'
    except BaseException as exc:
        error = exc
        status = 'FAILED_WITH_PRESERVED_EVIDENCE'
    finally:
        # Terminal local evidence is produced even before a publisher can exist.
        try:
            if ledger is None and (output / 'evaluation/RECOVERY351.json').exists():
                # preload may reject a new UNKNOWN after constructing the ledger.
                # Recover its read view without asking for another next unit.
                try:
                    from research.act_continuation_20261027.recovery351.evidence import Evidence
                    from research.act_continuation_20261027.recovery351.adapter import RecoveryLedger
                    evidence = Evidence(root, scope['inheritance'])
                    ledger = RecoveryLedger(output/'evaluation', evidence.value['contract'],
                        scope=scope, evidence=evidence, runtime=runtime)
                except Exception:
                    pass  # Admission/evidence failure must not be relabelled a valid view.
            summary = ledger.summary() if ledger else None
            new_rows = [];native_rows=[]
            if ledger:
                for unit in dict.fromkeys(list(ledger.units)+list(ledger.native_units)):
                    if ledger.state(unit) in ('SUCCESS','FAILURE','INVALID_INITIAL'):
                        from native import COMMIT
                        d=ledger.directory(unit)
                        if (d/COMMIT).exists():
                            if unit not in inherited_native:native_rows.append(read(d/COMMIT))
                        else:new_rows.append(read(d/'COMMIT.json'))
            terminal = dict(status=status, scope_sha256=digest(scope), summary=summary,
                inherited_measured=ledger.inherited_rows() if ledger else None,
                new_original_commits=new_rows, inherited_native_commits=list(inherited_native.values()), native_local_commits=native_rows, error_type=type(error).__name__ if error else None,
                denominator=384, confirmatory_statistics_allowed=False,
                statistics_withheld='Original384 includes two unresolved inherited UNKNOWNs',
                provider_release_confirmed=False)
            durable_new(output / 'WORKER_TERMINAL.json', terminal)
        finally:
            models.clear()
    if error is not None:
        raise error
    return terminal
