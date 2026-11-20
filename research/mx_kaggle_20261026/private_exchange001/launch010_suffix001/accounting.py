"""Fresh suffix ledger with separately labelled inherited derived costs.

Never reconstructs or resumes the missing MX009 journal. The original Ledger
class is supplied from the verified scientific source by the root launcher.
"""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import time


def exclusive(path, value):
    with Path(path).open('x', encoding='utf8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def ledger_factory(original, assessment, proposal):
    assessment=deepcopy(assessment);proposal=deepcopy(proposal)
    expected=assessment['native_residual_derived']
    limits=proposal['new_native_caps']
    if (assessment['ledger_restored'] is not False or proposal['raw_ledger_gap_preserved'] is not True
        or proposal['units']!=assessment['prospective_units']
        or proposal['contract_sha256']!=assessment['contract_sha256']
        or proposal['endpoint']==assessment['old_endpoint']
        or '@' not in proposal['endpoint']
        or proposal['endpoint'].rsplit('@',1)[1]==assessment['old_endpoint'].rsplit('@',1)[1]
        or proposal['inherited_native_charged_derived']!=assessment['native_charged_derived']
        or proposal['inherited_elapsed_upper_s']!=assessment['conservative_cumulative_eval_elapsed_upper_s']):
        raise ValueError('Exact new suffix and inherited evidence required')
    if type(proposal['wall_seconds']) is not int or proposal['wall_seconds']<=0:
        raise ValueError('Finite positive root-selected new runtime required')
    if set(limits)!=set(expected):raise ValueError('Native dimensions differ')
    for key,value in limits.items():
        if type(value) is not int or not assessment['full18_worst_case_new_charges'][key]<=value<=expected[key]:
            raise ValueError('Insufficient or enlarged native cap')
    binding=dict(schema='mx009.derived-baseline-fresh-suffix.v1', assessment=assessment,
                 proposal=proposal, original009_ledger_restored=False,
                 new_ledger_scope='NEW_SUFFIX_ONLY_NOT_CUMULATIVE_HISTORY')
    bound_id=hashlib.sha256(json.dumps(binding,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

    class SuffixLedger(original):
        def __init__(self, run, identity, storage, *, limits_override=None):
            path=Path(run)
            if path.exists():raise ValueError('Fresh ledger only; reconcile interrupted suffix separately')
            if limits_override is not None:raise ValueError('Frozen suffix limits cannot be overridden')
            self.suffix_index=0
            self.suffix_started=time.monotonic()
            super().__init__(path, dict(original_identity=identity, suffix_binding=bound_id),
                             storage, limits_override=limits)
            exclusive(path/'INHERITED_DERIVED_BASELINE.json',binding)

        def tick(self):
            if time.monotonic()-self.suffix_started>=proposal['wall_seconds']:
                raise TimeoutError('Prospective suffix time bound reached')
            super().tick()

        def begin_unit(self,key):
            if self.suffix_index>=len(proposal['units']) or key!=proposal['units'][self.suffix_index]:
                raise ValueError('Suffix order changed or old case replayed')
            self.tick()
            super().begin_unit(key)
            exclusive(self.run/('SUFFIX_OPENED_'+str(self.suffix_index).zfill(2)+'.json'),
                      dict(unit=key,binding_sha256=bound_id))
            self.suffix_index+=1

        def cumulative_evidence(self):
            elapsed=time.monotonic()-self.suffix_started
            if not math.isfinite(elapsed) or elapsed<0:raise ValueError('Invalid elapsed measurement')
            # Pending reservations are charged, never refunded on uncertainty.
            return dict(schema='mx009.derived-cumulative-accounting.v1',binding_sha256=bound_id,
                inherited_native_charged_derived=assessment['native_charged_derived'],
                new_native_charged=dict(self.used),new_native_confirmed=dict(self.confirmed),
                cumulative_native_charged_derived={k:assessment['native_charged_derived'][k]+self.used[k] for k in limits},
                original009_elapsed_s=None,original009_ledger_restored=False,
                inherited_elapsed_upper_s=proposal['inherited_elapsed_upper_s'],new_elapsed_s=elapsed,
                cumulative_elapsed_upper_s=proposal['inherited_elapsed_upper_s']+elapsed,
                pending=deepcopy(self.pending),opened_suffix_cases=self.suffix_index,
                failed007_charged_preserved_separately=assessment['failed007_charged_preserved_separately'],
                raw_gap=assessment['unknown_raw_state'])

    return SuffixLedger
