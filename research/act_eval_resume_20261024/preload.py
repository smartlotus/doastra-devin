"""Require restored committed evidence before any successor model load."""
from pathlib import Path
from .restore import restore,validate_plan
from research.pusht_formal_eval_20261024.ledger import read,digest,file_sha
from research.act_eval_suffix_20261024.continuation import SuffixLedger


def ensure(root,plan,target,contract,decision,manifest,reader):
    root=Path(root).resolve();target=Path(target).resolve();target.relative_to(root)
    if plan['contract']!=contract or plan['decision']!=decision or plan['successor_manifest']!=manifest:
        raise ValueError('Resume inputs differ from frozen deployment')
    validate_plan(root,plan)
    if not target.exists():
        if reader is None:raise ValueError('Bootstrap must restore evidence before worker dispatch')
        restore(root,plan,target,reader)
    receipt=read(target/'RESTORE_VERIFIED.json')
    expected=dict(plan_sha256=digest(plan),counts=plan['expected_counts'],next_unit=plan['next_unit'],
        scientific_calls=0,launch_admitted=False)
    if receipt!=expected:raise ValueError('Verified restore receipt missing or changed')
    ledger=SuffixLedger(target,contract,manifest,root=root)
    old=root/plan['predecessor_run']/'RETURNED/work/evaluation/episodes'
    for unit in plan['completed_units']:
        directory=ledger.directory(unit['id'])
        if file_sha(directory/'COMMIT.json')!=file_sha(old/digest(unit['id'])/'COMMIT.json'):
            raise ValueError('Inherited committed result changed')
        ledger.state(unit['id'])
    ledger.next_unit()  # Any additional UNKNOWN blocks model loading.
    return ledger
