"""Exact original model/native/qualification/evaluation/persistence calls."""
import time
from pathlib import Path
from research.pusht_formal_eval_20261024.ledger import read, file_sha, digest
from ..evidence import require, checked, Evidence
from ..adapter import admission
from .core import StopBeforeUnit


def validate(root, config):
    root = Path(root).resolve()
    scope = read(checked(root, config['scope']))
    require(scope['cpu_only'] is False, 'Production rejects CPU fixtures')
    job = read(checked(root, config['job']))
    runtime = dict(deployment_identity=scope['deployment_identity'],
                   actual_notebook_uuid=job['notebook_uuid'])
    evidence = Evidence(root, scope['inheritance'])
    admission(root, scope, evidence, **runtime)
    required = {'research/act_continuation_20261027/recovery351/worker002/'+n for n in
                ('core.py','production.py','supervisor.py','__init__.py')}
    required |= {'research/pusht_formal_eval_20261024/models.py',
                 'research/act_time_mix_20261021/formal_v1/cloud_entry.py',
                 'research/act_eval_suffix_kaggle_20261026/prospective_mainline001/owned.py',
                 'research/pusht_formal_act_20261024/portable_unit/provider_persistence.py',
                 'research/pusht_formal_act_20261024/portable_unit/access_boundary.py'}
    refs = {r['path']:r for r in scope['source']}
    require(required <= set(refs), 'Worker/persistence/supervisor source closure')
    for path in required:
        checked(root, refs[path])
    require(config['output'] != config['terminal_output'], 'Separate terminal output required')
    for key in ('output','terminal_output'):
        (root / config[key]).resolve().relative_to(root)
    for key in ('closeout_reserve_seconds','stop_grace_seconds'):
        value = config[key]
        require(type(value) in (int,float) and 0 < value < scope['budget']['wall_seconds'],
                'Explicit bounded supervisor allocation')
    require(config['stop_grace_seconds'] < config['closeout_reserve_seconds'], 'Closure reserve must exceed stop grace')
    require(set(config['models']) == set(evidence.value['contract']['model_bindings']), 'Exact original four models')
    paths = {name:checked(root, config[name]) for name in ('training','native_manifest','runtime_manifest')}
    from research.pusht_formal_eval_20261024.models import validate as validate_model
    training = read(paths['training'])
    for name in config['models']:
        _, model, _ = validate_model(root, config['models'][name], training, name)
        require(all(model.get(k) == v for k,v in evidence.value['contract']['model_bindings'][name].items()),
                'Original contract versus actual model')
    from research.pusht_formal_eval_20261024.qualify import validate_plan
    validate_plan(root, evidence.value['decision'])
    return scope, runtime, paths


class Hooks:
    cpu_only = False

    def __init__(self, root, config, scope, paths):
        self.root, self.config, self.scope, self.paths = Path(root), config, scope, paths
        self.boundary = None

    def before(self, unit):
        if time.time() >= self.scope['started_wall'] + self.scope['budget']['wall_seconds'] - self.config['closeout_reserve_seconds']:
            raise StopBeforeUnit()
        if self.boundary is not None:
            from research.pusht_formal_act_20261024.portable_unit.access_boundary import complete_unit, ScopedStop
            try:
                with complete_unit(self.boundary):
                    pass
            except ScopedStop as exc:
                raise StopBeforeUnit() from exc

    def setup(self, root, output):
        from research.pusht_formal_act_20261024.portable_unit.access_boundary import from_manifest
        from research.pusht_formal_act_20261024.portable_unit.provider_persistence import Publisher
        from research.act_eval_suffix_20261024.evaluate import event_writer
        manifest = read(self.paths['runtime_manifest'])
        self.boundary = from_manifest(root, manifest)
        self.publisher = Publisher.from_manifest(root, manifest, self.boundary)
        self.event, self.counts = event_writer(output / 'MODEL_LOAD_EVENTS.jsonl', {'model_load_entered':4})

    def load(self, name):
        from research.pusht_formal_eval_20261024.models import load
        from research.pusht_formal_act_20261024.portable_unit.access_boundary import complete_unit
        with complete_unit(self.boundary):
            return load(self.root, self.config['models'][name], read(self.paths['training']), name, self.event)

    def qualify(self, root, contract, decision, output, models, scope):
        from research.act_eval_suffix_20261024.worker import qualification_receipt
        return qualification_receipt(root, contract, decision, output, models, self.publisher,
            continuation_id=scope['continuation_id'], deployment_identity=scope['deployment_identity'])

    def evaluate(self, contract, folder, models, factory, before):
        from research.act_eval_suffix_20261024.evaluate import evaluate
        from research.act_time_20261021.formal_native import Native
        from research.pusht_formal_eval_20261024.persistence import EpisodePublisher
        episodes = EpisodePublisher(folder, contract, self.publisher)
        return evaluate(contract, folder, models,
            lambda event:Native(self.paths['native_manifest'], event),
            episodes.publish_unit, episodes.publish_open, before_unit=before, ledger_factory=factory)
