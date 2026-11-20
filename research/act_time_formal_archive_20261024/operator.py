"""Scoped human controls; observation never changes cloud or run state."""
import argparse
import json
from pathlib import Path
import time

from .host_admission import ROOT
from research.act_time_20261021.formal_contract import read

REPORT = ROOT / 'reports/act_time_formal_archive_20261024'
RUN = REPORT / 'run001'


def snapshot(run=RUN):
    run = Path(run)
    result = dict(run=str(run), observed_epoch=time.time(), status='NOT_STARTED',
                  confirmed_episodes=None, planned_episodes=36, cloud_state='UNKNOWN')
    if not run.exists():
        return result
    result['status'] = 'RUN_PRESENT_OBSERVATION_REQUIRED'
    from scripts.colab_maintenance_20261021.runtime.lifecycle import process_observation
    for label, relative, field in [('guard', 'guard/OWNER.json', None),
                                    ('controller', 'guard/CONTROLLER_STARTED.json', 'child')]:
        path = run / relative
        if path.exists():
            owner = read(path)
            result[label] = process_observation(owner[field] if field else owner)
    observations = list(run.glob('OBSERVATION_*.json'))
    if observations:
        latest = max(observations, key=lambda p: int(p.stem.rsplit('_', 1)[1]))
        value = read(latest)
        result['last_observation_epoch'] = value['epoch']
        result['last_observation_age_seconds'] = max(0, time.time() - value['epoch'])
        result['observed_receipts'] = sorted(value['files'])
    if (run / 'STOP').exists():
        result['status'] = 'STOP_REQUESTED_NOT_CONFIRMED_PAUSED'
    if (run / 'BOOTSTRAP_READY.json').exists():
        result['inputs_ready'] = True
    if (run / 'RAW_ACCEPTANCE.json').exists():
        acceptance = read(run / 'RAW_ACCEPTANCE.json')
        counts = acceptance['audit']['counts']
        result['confirmed_episodes'] = sum(counts[k] for k in ('SUCCESS', 'FAILURE', 'INVALID_INITIAL'))
        result['status'] = acceptance['status']
    if (run / 'CONTROLLER_FINAL.json').exists():
        final = read(run / 'CONTROLLER_FINAL.json')
        result['status'] = 'CONTROLLER_ENDED'
        result['release_status'] = final['release']['status']
        if final['release']['status'] == 'RELEASE_CONFIRMED':
            result['cloud_state'] = 'RELEASE_CONFIRMED'
    if (run / 'FINAL_ACCEPTANCE.json').exists():
        result['status'] = 'FORMAL36_VERIFIED_AND_RELEASED'
    elif (run / 'PAUSE_ACCEPTANCE.json').exists():
        result['status'] = 'PAUSED_DURABLE_AND_RELEASED_NOT_COMPLETE'
    return result


def request_stop(run=RUN):
    run = Path(run)
    if not run.is_dir():
        raise ValueError('Run has not started; no STOP file created')
    if (run / 'CONTROLLER_FINAL.json').exists() or (run / 'FINAL_ACCEPTANCE.json').exists():
        raise ValueError('Controller already ended; preserve its terminal evidence')
    with (run / 'STOP').open('a', encoding='utf8'):
        pass
    return dict(status='STOP_REQUESTED_NOT_CONFIRMED_PAUSED', run=str(run))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['launch', 'pause', 'status', 'monitor', 'resume'])
    action = parser.parse_args().action
    if action == 'launch':
        from .launch import launch
        print(json.dumps(launch(REPORT / 'HOST_BINDING_001.json', REPORT / 'ADMISSION_001.json')))
    elif action == 'pause':
        print(json.dumps(request_stop()))
    elif action == 'resume':
        print('Automatic replay is disabled. Inspect this exact run and provider evidence; '
              'UNKNOWN units cannot be replayed and STOP must not be deleted. '
              'A verified continuation binding is required before resuming.')
        return 2
    elif action == 'status':
        print(json.dumps(snapshot(), indent=2))
    else:
        import msvcrt
        print('ACT-TIME formal36 read-only monitor. Q closes this display only.')
        while True:
            print(json.dumps(snapshot(), indent=2), flush=True)
            for _ in range(50):
                if msvcrt.kbhit():
                    key = msvcrt.getwch()
                    if key in ('\x00', '\xe0'):
                        msvcrt.getwch()
                    elif key.lower() == 'q':
                        return 0
                time.sleep(.1)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
