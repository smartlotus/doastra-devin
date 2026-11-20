"""Create a reviewable UNBOUND proposal; never rents a VM or starts an episode."""
import argparse
from pathlib import Path
from .formal_contract import ARMS, CONDITIONS, REQUIRED, file_sha, units, validate
from .formal_ledger import durable_new


def prepare(root, output):
    root = Path(root).resolve()
    reservation = Path('reports/dispatch_admission_20261022/ACT_ROOT_RESERVATION_RECEIPT_001.json')
    c = dict(schema='act-time.formal36.v1', task='ACT-TIME-FORMAL36-001',
             owner_thread='01a15f00-677a-7382-b9ae-2cfbdee04592', status='PREPARED_UNBOUND_NOT_LAUNCHABLE',
             seed=7101, dose=96, final_step=5000, checkpoint_selection='fixed_final',
             development_roots=list(range(2036307000,2036307006)), arms=ARMS, conditions=CONDITIONS,
             episodes=36, optimizer_updates=0, confirmation_pool='EXCLUDED', max_controls=1000,
             success=dict(distance_m=.015,yaw_deg=5,mode='first_simultaneous'),
             primary_contrast='ACT_TE-ACT_H6', secondary_contrasts=['ACT_TE-ACT_H1','ACT_H1-ACT_H6'],
             technical_failure='STOP_PRESERVE_UNKNOWN_NO_REPLAY_OR_REPLACEMENT',
             initial_success='INVALID_INITIAL_PRESERVED_IN_36_DENOMINATOR',
             action='absolute XY metres; no clipping; historical source physical envelope abs<=1',
             inference_seed='root + 1000000 + 7101', parameter_search=False,
             initial_hashes=dict(status='UNBOUND',mode='capture_before_first_query_and_require_exact_pairing'),
             user_time_cap='NO_USER_CAP',user_CU_cap='NO_USER_CAP')
    c['unit_order'] = units(c)
    c['scientific_scope'] = {k:v for k,v in c.items() if k not in ('status','scientific_scope')}
    c['bindings'] = {k:dict(status='UNBOUND') for k in REQUIRED}
    c['bindings']['reservation'] = dict(status='BOUND',path=reservation.as_posix(),sha256=file_sha(root/reservation))
    c['source_sha256'] = {p.relative_to(root).as_posix():file_sha(p)
                          for p in (root/'research/act_time_20261021').glob('formal_*.py')}
    c['source_sha256']['research/act_time_20261021/serving.py'] = file_sha(root/'research/act_time_20261021/serving.py')
    validate(c,root,require_bound=False);durable_new(output,c)
    return c


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();prepare(a.root,a.output)
