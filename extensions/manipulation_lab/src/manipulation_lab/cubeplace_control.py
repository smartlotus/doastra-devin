"""Preview and exact-operation controls for the registered CubePlace comparison."""
import argparse
import json

from .cubeplace_schedule import schedule
from .storage import inside


def main():
    parser = argparse.ArgumentParser(description='CubePlace preparation and exact-operation control')
    parser.add_argument('action', choices=('preview', 'launch', 'confirm', 'pause', 'resume'))
    parser.add_argument('--operation')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if args.action == 'preview':
        plan = schedule()
        from .cubeplace_operation import verify_preparation
        try:
            verify_preparation()
            status, remaining = 'READY_FOR_EXPLICIT_LAUNCH', ['await explicit CP1–CP3 launch; CP4 requires separate authorization and its development gate']
        except (RuntimeError, ValueError, OSError) as exc:
            status, remaining = 'PREPARATION_INCOMPLETE', [str(exc)]
        print(json.dumps({'status': status, 'plan': plan, 'remaining': remaining, 'executed': False}, indent=2))
        return 0
    if args.action in ('launch', 'confirm'):
        if args.action == 'confirm' and not args.operation:
            parser.error('Confirmation requires the exact development operation path')
        if not args.execute:
            print(json.dumps({'action': args.action, 'plan': schedule('confirmation' if args.action == 'confirm' else 'development'),
                              'executed': False}, indent=2))
            return 0
        from .cubeplace_operation import launch
        result = launch(development_operation=args.operation if args.action == 'confirm' else None)
        print(json.dumps(result, indent=2))
        return 0
    if not args.operation:
        parser.error('Specify the exact operation path')
    operation = inside(args.operation)
    from .cubeplace_operation import verify_request
    verify_request(operation)
    if not args.execute:
        print(json.dumps({'action': args.action, 'operation': str(operation), 'executed': False}))
        return 0
    if args.action == 'pause':
        from .operator import pause
        result = pause(operation)
    else:
        from .cubeplace_operation import resume
        result = resume(operation)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
