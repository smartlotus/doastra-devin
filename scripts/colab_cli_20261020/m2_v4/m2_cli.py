"""One M2 alias and official numeric usage; uses the existing official CLI setup."""
import json
import sys
import time

from scripts.colab_cli_20261020 import cli as base
from scripts.colab_cli_20261020.m2_v4.m2_common import (
    SESSION, OWNER, PLAN, LOCAL, ROOT, PRECISION, read, write, sha, require, digest,quota_admission)

original_scope = base.check_scope


def validate_launch():
    contract = read(PLAN / 'EXECUTION_CONTRACT.json')
    require(contract['contract_id'] == digest({k: v for k, v in contract.items() if k != 'contract_id'}),
            'Executable M2 contract drift')
    ticket = read(PLAN / 'PUBLIC_TICKET.json')
    require(ticket['status'] == 'LAUNCH_ADMITTED_TO_ORIGINAL_OWNER' and ticket['task_id'] == 'M2_COLLECT'
            and ticket['owner_thread'] == OWNER and ticket['contract_id'] == contract['contract_id']
            and ticket['maximum_cpu_assignments'] == 1 and ticket['maximum_gpu_assignments'] == 0
            and ticket['maximum_lease_seconds'] == contract['maximum_lease_seconds'] and ticket['maximum_shared_account_decrease_cu'] == 2
            and time.time() < ticket['allocation_authorization_expires_wall']
            and time.time() <= contract['latest_allocation_epoch'], 'Fresh exact M2 resource admission required')
    quota_admission(ticket,contract['capacity']['provider_required_free_bytes'])
    for relative, expected in contract['source_sha256'].items():
        require(sha(ROOT / relative) == expected, 'Frozen M2 source drift: ' + relative)
    require((LOCAL / 'ALLOCATION_REQUEST.json').exists(), 'One allocation request must be registered first')
    from .owner_identity import require_owner
    require_owner(read(LOCAL/'LAUNCHER_OWNER.json'))
    return contract


def scoped(arguments):
    if not arguments or arguments[0] in {'help', 'version', 'sessions', 'usage'} or '--help' in arguments:
        return original_scope(arguments)
    names = [arguments[i+1] for i, value in enumerate(arguments[:-1]) if value in {'-s', '--session'}]
    if names != [SESSION] or arguments[0] == 'drivemount':
        raise SystemExit('M2 controls exactly its own CPU; no mount or other line')
    if arguments[0] == 'new':
        validate_launch()
        write(LOCAL / 'CLI_NEW_CLAIM.json', dict(requests=1, wall=time.time()))
    return original_scope(arguments)


def main():
    if sys.argv[1:] == ['reconcile-request']:
        from .allocation import invoke_existing_cli_setup, reconcile_configured
        sys.argv = [sys.argv[0], 'sessions']
        invoke_existing_cli_setup(base, lambda state: print(json.dumps(reconcile_configured(state))))
        return
    if sys.argv[1:2] == ['new']:
        from .allocation import invoke_existing_cli_setup, allocate_configured
        base.OWN_CPU_SESSIONS.add(SESSION)
        base.check_scope = scoped
        def command(state):
            contract = validate_launch()
            endpoint = allocate_configured(state, contract)
            print(json.dumps(dict(status='PERSISTENT_CPU_ASSIGNMENT_BOUND', endpoint=endpoint)))
        invoke_existing_cli_setup(base, command)
        return
    if sys.argv[1:] == ['budget-json']:
        # Only change this process's formatter. The official command still makes
        # exactly its normal get_consumption_user_info() call with existing auth.
        import colab_cli.commands.usage as usage
        usage.format_consumption_status = lambda info: json.dumps(dict(
            status='EXACT_OFFICIAL_BUDGET_SAMPLE', precision_source=PRECISION,
            balance=info.paid_compute_units_balance,
            account_total_rate_cu_hour=info.consumption_rate_hourly, sample_epoch=time.time()))
        sys.argv = [sys.argv[0], 'usage']
    base.OWN_CPU_SESSIONS.add(SESSION)
    base.check_scope = scoped
    base.main()


if __name__ == '__main__': main()
