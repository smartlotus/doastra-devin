"""One new M1 alias; no access to other branches or historical timing VMs."""
import sys
import time
from scripts.colab_cli_20261020 import cli as base
from scripts.colab_cli_20261020 import m1_control as task

original_scope = base.check_scope


def scoped(arguments):
    if not arguments or arguments[0] in {'help', 'version', 'sessions', 'usage'} or '--help' in arguments:
        return original_scope(arguments)
    names = []
    for index, argument in enumerate(arguments):
        if argument in {'-s', '--session'} and index + 1 < len(arguments):
            names.append(arguments[index + 1])
        elif argument.startswith('--session='):
            names.append(argument.split('=', 1)[1])
    if names != [task.SESSION] or arguments[0] == 'drivemount':
        raise SystemExit('M1 API transport permits only its own new CPU; no Drive mount')
    if arguments[0] == 'new':
        plan = task.read(task.PLAN / 'PLAN.json')
        task.verify_plan(plan)
        task.admission(task.read(task.PLAN / 'PUBLIC_TICKET.json'), task.read(task.PLAN / 'T0.json'),
                       plan, time.time())
        if not (task.LOCAL / 'ALLOCATION_REQUEST.json').exists():
            raise SystemExit('M1 finite controller must register the one allocation request')
        task.write(task.LOCAL / 'CLI_NEW_CLAIM.json', {'wall': time.time(), 'requests': 1})
    return original_scope(arguments)


def main():
    base.OWN_CPU_SESSIONS.add(task.SESSION)
    base.check_scope = scoped
    base.main()


if __name__ == '__main__':
    main()
