"""Prepare, validate and run the reference-path probe. It never starts downstream work."""
import argparse
import json
import sys
from pathlib import Path
from research.skill_recovery import common
from . import config, probe


def status():
    path = Path(config.RUN) / 'PIPELINE_STATE.json'
    state = common.read_json(path) if path.exists() else {'status': 'PREPARED_NOT_LAUNCHED'}
    done = len(list((Path(config.RUN) / 'units/probe').glob('*.json'))) if Path(config.RUN).exists() else 0
    state['episodes_committed'] = done
    return state


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare', 'run', 'status'])
    parser.add_argument('--user-note', required=False)
    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    if args.command == 'status':
        print(json.dumps(status())); return 0
    if args.command == 'prepare':
        cfg = config.prepare()
        print(json.dumps({'status': 'PREPARED_NOT_LAUNCHED', 'digest': cfg['digest'],
                          'episodes': cfg['episodes'],
                          'strata': {k: len(v) for k, v in cfg['strata'].items()}}))
        return 0
    if not args.user_note:
        raise ValueError('an explicit user note is required to run the probe')
    cfg = config.load()
    config.validate(cfg)
    run_root = Path(cfg['run'])
    run_root.mkdir(parents=True, exist_ok=True)
    common.write_json(run_root / 'PIPELINE_STATE.json',
                      {'status': 'RUNNING', 'contract_digest': cfg['digest'],
                       'user_authorization': args.user_note, 'created_utc': common.now_utc()})
    try:
        report = probe.run(cfg)
    except BaseException as exc:
        state = common.read_json(run_root / 'PIPELINE_STATE.json')
        state.update(status='PAUSED' if type(exc).__name__ == 'Paused' else 'FAILED',
                     last_error='%s: %s' % (type(exc).__name__, exc))
        common.write_json(run_root / 'PIPELINE_STATE.json', state)
        raise
    common.write_json(run_root / 'PIPELINE_STATE.json',
                      dict(common.read_json(run_root / 'PIPELINE_STATE.json'), status='COMPLETE',
                           result_sha256=common.sha256_file(run_root / 'PROBE_RESULT.json')))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
