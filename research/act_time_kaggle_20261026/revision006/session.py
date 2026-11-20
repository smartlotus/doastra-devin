"""One prospective load, then unchanged formal36 with the same live model.

No science at import. A session cannot be reconstructed from a ticket after VM
loss. The original qualification is never called and no receipt tier is patched.
"""
from pathlib import Path
import time

from research.act_time_20261021.formal_contract import digest, read
from research.act_time_20261021.formal_ledger import Ledger, durable_new
from research.act_time_kaggle_20261026.prepare import CONTRACT_ID
from research.act_time_kaggle_20261026.prospective import validate_plan


class Session:
    def __init__(self, root, contract_path, output, plan_path, boot_id, publisher, boot_reader):
        self.root=Path(root); self.contract_path=Path(contract_path);self.output=Path(output)
        self.plan_path=Path(plan_path);self.boot_id=boot_id;self.publisher=publisher
        self.boot_reader=boot_reader;self.contract=read(contract_path);self.plan=read(plan_path)
        validate_plan(self.plan,self.contract,boot_id)
        if digest(self.contract)!=CONTRACT_ID:raise ValueError('Original36 identity differs')
        self.ledger=Ledger(self.output/'formal',self.contract)
        self.ledger.next_unit()  # unresolved formal OPEN before qualification/model
        self.entered=False;self.live=None

    def qualify(self, runner=None):
        if self.entered or self.live is not None:raise RuntimeError('One prospective entry only')
        self.entered=True
        if self.boot_reader()!=self.boot_id:raise RuntimeError('Boot changed')
        self.publisher.boundary('prospective-qualification')
        if runner is None:
            from research.act_time_kaggle_20261026.prospective import run as runner
        self.live=runner(self.root,self.contract_path,self.output/self.plan['id'],
                         self.plan_path,self.boot_id,self.publisher)
        model,stats,identity,qualification=self.live
        if (qualification.get('status')!='PROSPECTIVE_QUALIFICATION_PASS'
                or qualification.get('boot_id')!=self.boot_id
                or qualification.get('model_identity')!=identity
                or qualification.get('contract_identity')!=digest(self.contract)):
            self.live=None;raise ValueError('Same-boot prospective result differs')
        return qualification

    def evaluate(self, evaluator=None, native_factory=None, before_unit=None):
        if self.live is None or self.boot_reader()!=self.boot_id:
            raise RuntimeError('Same live qualified model required; never reload')
        self.ledger.next_unit()
        model,stats,identity,qualification=self.live
        if evaluator is None:
            from research.act_time_20261021.formal_evaluate import evaluate as evaluator
        if native_factory is None:
            from research.act_time_20261021.formal_native import Native
            native_factory=lambda event:Native(self.root/self.contract['bindings']['native_package']['path'],event)
        def boundary(unit):
            if self.boot_reader()!=self.boot_id:raise RuntimeError('Boot changed before unit')
            self.publisher.boundary(unit)
            if before_unit is not None:before_unit(unit)
        return evaluator(self.contract,self.output/'formal',model,stats,identity,native_factory,
                         self.publisher.publish_unit,self.publisher.publish_open,before_unit=boundary)

    def snapshot(self):
        return dict(boot_id=self.boot_id,qualification_entered=self.entered,
                    live_model_retained=self.live is not None,ledger=self.ledger.summary(),
                    historical_loads_preserved=2,closed036='CLOSED_NOT_RESTARTED')
