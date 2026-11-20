"""Task-scoped adapter around the existing qualified mainline SDK implementation.

Only process-local configuration changes. Shared source, index, credentials and
other aliases are never modified. No allocation without the exact public ticket.
"""
from pathlib import Path
import sys
from research.pusht_min_train_20261021 import sdk as backend
from research.pusht_act_pool_20261021.portable_unit.manifest import read,digest,sha

ROOT=Path(__file__).resolve().parents[2]
PLAN=ROOT/'plans/act_time_mix_20261021'
LOCAL=ROOT/'reports/act_time_mix_20261021/local/execution'
ALIAS='mx01-min-native-act-t4-20261021'
OWNER='01a15f00-70bc-78e2-a595-8e064a81be57'


def grant():
    c=read(PLAN/'CONTRACT.json');t=read(PLAN/'PUBLIC_TICKET.json')
    if (c['contract_id']!=digest({k:v for k,v in c.items() if k!='contract_id'}) or
        t['contract_id']!=c['contract_id'] or t['owner_thread']!=OWNER or
        t['policy_mode']!='NO_USER_TIME_OR_CU_CAPS_PARALLEL_MINIMAL_LOOPS' or
        t['user_CU_cap']!='NO_USER_CAP' or t['user_time_cap']!='NO_USER_CAP' or
        t.get('status')!='MX01_MIN_TRAIN_ADMITTED'):
        raise ValueError('Exact current MX contract/owner and public ticket required')
    if c['workload']['actual_optimizer_updates']!=8 or c['workload']['formal_updates']!=0:
        raise ValueError('Only the two-arm engineering3+1 scope is admitted')
    for path,value in c['source_sha256'].items():
        if sha(ROOT/path)!=value:raise ValueError('Frozen source drift: '+path)
    return c


def main():
    # This is a local adapter context, isolated in this CLI process. It does not
    # alter the mainline module on disk or any other process's Python globals.
    backend.LOCAL=LOCAL;backend.PLAN=PLAN;backend.ALIAS=ALIAS;backend.grant=grant
    if sys.argv[1]=='verify-final':raise ValueError('Use the MX independent result readback, not mainline report paths')
    backend.main()


if __name__=='__main__':main()
