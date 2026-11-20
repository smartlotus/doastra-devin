"""Prepare, launch and report the disjoint-pool confirmation. Manual launch only, no downstream stage."""
import argparse
import json
from pathlib import Path
from research.skill_recovery import common
from . import config, runner


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare', 'run', 'status'])
    parser.add_argument('--user-note')
    args = parser.parse_args(list(__import__('sys').argv[1:] if argv is None else argv))
    state_path = Path(config.RUN) / 'PIPELINE_STATE.json'
    if args.command == 'status':
        state = json.loads(state_path.read_text(encoding='utf-8')) if state_path.exists() else {'status': 'PREPARED_NOT_LAUNCHED'}
        state['episodes_committed'] = len(list(Path(config.RUN).glob('model_*/units/diagnostic/*.json')))
        print(json.dumps({key: value for key, value in state.items() if key != 'user_authorization'}))
        return 0
    if args.command == 'prepare':
        cfg = config.prepare()
        print(json.dumps({'status': 'PREPARED_NOT_LAUNCHED', 'digest': cfg['digest'],
                          'episodes': cfg['episodes'], 'base_seed': cfg['base_seed'],
                          'prior_pool_ranges': config.disjointness([])['prior_pool_ranges']}))
        return 0
    if not args.user_note:
        raise ValueError('explicit launch note required')
    cfg = config.load()
    config.validate(cfg)
    Path(cfg['run']).mkdir(parents=True, exist_ok=True)
    common.write_json(state_path, {'status': 'RUNNING', 'contract_digest': cfg['digest'],
                                   'user_authorization': args.user_note, 'created_utc': common.now_utc()})
    try:
        report = runner.run(cfg, cfg['run'])
    except BaseException as exc:
        common.write_json(state_path, dict(common.read_json(state_path),
                                            status='PAUSED' if type(exc).__name__ == 'Paused' else 'FAILED',
                                            last_error='%s: %s' % (type(exc).__name__, exc),
                                            episodes_committed=len(list(Path(cfg['run']).glob(
                                                'model_*/units/diagnostic/*.json')))))
        raise
    common.write_json(Path(cfg['run']) / 'RESULT.json', report)
    common.write_json(state_path, dict(common.read_json(state_path), status='COMPLETE',
                                        completed_utc=common.now_utc(),
                                        result_sha256=common.sha256_file(Path(cfg['run']) / 'RESULT.json')))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
