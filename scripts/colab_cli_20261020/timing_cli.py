"""Process-local single-alias extension; the original CLI source stays unchanged."""
from pathlib import Path
import json
import math
import sys
import time

from scripts.colab_cli_20261020 import cli as base

SESSION='pusht-mainline-timing-diagnostic-cpu-20261021'
original_scope=base.check_scope


def scoped(arguments):
    if not arguments or arguments[0] in {'help','version','sessions','usage'} or '--help' in arguments or '-h' in arguments:
        return original_scope(arguments)
    names=[]
    for i,arg in enumerate(arguments):
        if arg in {'-s','--session'} and i+1<len(arguments):names.append(arguments[i+1])
        elif arg.startswith('--session='):names.append(arg.split('=',1)[1])
    if names!=[SESSION]:raise SystemExit('This diagnostic wrapper only controls its exact named CPU.')
    if arguments[0]=='new':
        path=base.ROOT/'plans/pusht_pool_a160_20261021_v1/SAVED_TIMING_RESOURCE_AUTHORIZATION.json'
        if not path.is_file():raise SystemExit('New finite diagnostic resource authority is missing.')
        a=json.loads(path.read_text(encoding='utf-8-sig'));expiry=a.get('allocation_authorization_expires_wall')
        if (a.get('status')!='USER_AUTHORIZED' or not a.get('direct_human_authorization_reference') or
                a.get('maximum_cpu_assignments')!=1 or a.get('maximum_gpu_assignments')!=0 or
                a.get('maximum_lease_seconds')!=900 or a.get('maximum_shared_account_decrease_cu')!=.5 or
                type(expiry) not in (int,float) or not math.isfinite(expiry) or expiry<=time.time()):
            raise SystemExit('Exact fresh diagnostic CPU authority required.')
    return original_scope(arguments)


def main():
    base.OWN_CPU_SESSIONS.add(SESSION)
    base.check_scope=scoped
    base.main()


if __name__=='__main__':main()
