"""Real Linux cold-boot preparation and late-binding preflight; no model/native/provider call."""
import argparse
import hashlib
import json
import os
import shutil
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

REPORT = Path(__file__).resolve().parents[4] / 'reports/act_continuation_20261027/recovery351/deployment003'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 ** 2), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    with Path(path).open('x', encoding='utf8') as stream:
        json.dump(value, stream, sort_keys=True, indent=2)
        stream.write('\n')


class PreflightStop(Exception):
    pass


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--packet', type=Path, required=True)
    p.add_argument('--home', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--report', type=Path, required=True)
    p.add_argument('--skip-bind', action='store_true')
    a = p.parse_args()
    a.packet = a.packet.resolve()
    a.home = a.home.resolve()
    a.output = a.output.resolve()
    a.report = a.report.resolve()
    for path in (a.home, a.output, a.report):
        if path.exists():
            raise SystemExit('Fresh paths required: ' + str(path))
    a.report.mkdir(parents=True)

    import pathlib
    boot_fixture = '00000000-0000-4000-8000-000000000000'
    real_boot = Path('/proc/sys/kernel/random/boot_id')
    if not real_boot.exists():
        original_read_text = pathlib.Path.read_text
        def read_text(self, *args, **kwargs):
            if str(self).replace('\\', '/') == '/proc/sys/kernel/random/boot_id':
                return boot_fixture
            return original_read_text(self, *args, **kwargs)
        pathlib.Path.read_text = read_text

    packet_sha = sha(a.packet)
    boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    observed_utc = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    observation = dict(schema='ACT_RECOVERY351_PREFLIGHT_OBSERVATION', observed_utc=observed_utc,
                       scope='FIXTURE_ONLY_NOT_RESOURCE_ADMISSION', provider_calls=0)
    observation_path = a.report / 'PREFLIGHT_OBSERVATION.json'
    save(observation_path, observation)
    notebook_uuid = str(uuid.uuid4())
    assignment = dict(status='ROOT_VERIFIED_ACT_RECOVERY351_ACTUAL_ASSIGNMENT',
                      task_id='ACT-RECOVERY351-20261027', source_packet_sha256=packet_sha,
                      resource_admitted=True, replacement=False,
                      provider_observation_sha256=sha(observation_path),
                      endpoint='lotus30/act-recovery351-preflight-fixture/version/1',
                      notebook_uuid=notebook_uuid, boot_id=boot)
    assignment_path = a.report / 'PREFLIGHT_ASSIGNMENT.json'
    save(assignment_path, assignment)
    grant = dict(access_token='FIXTURE_NOT_A_TOKEN_PREFLIGHT_ONLY',
                 expires_at_epoch=time.time() + 3600, scopes=['fixture'])
    grant_path = a.report / 'PREFLIGHT_GRANT.json'
    save(grant_path, grant)
    os.chmod(grant_path, 0o600)

    runtime_mount = a.home.with_name(a.home.name + '_runtime')
    training_mount = a.home.with_name(a.home.name + '_training')
    runtime_mount.mkdir()
    training_mount.mkdir()

    from . import cold_boot
    import research.act_eval_suffix_kaggle_20261026.prospective_mainline001.owned as owned
    original = owned.supervise
    calls = []
    def stop_before_child(argv, stop, *args, **kwargs):
        calls.append({'argv': [str(x) for x in argv], 'stop': str(stop)})
        raise PreflightStop('PREFLIGHT_STOP_BEFORE_CHILD')
    owned.supervise = stop_before_child
    entry_error = None
    try:
        try:
            cold_boot.entry(SimpleNamespace(packet=str(a.packet), packet_sha256=packet_sha,
                assignment=str(assignment_path), grant=str(grant_path),
                runtime_mount=str(runtime_mount), training_mount=str(training_mount),
                home=str(a.home), output=str(a.output)))
        except PreflightStop as error:
            entry_error = str(error)
    finally:
        owned.supervise = original
    if entry_error != 'PREFLIGHT_STOP_BEFORE_CHILD':
        raise AssertionError('Entry did not stop before child: ' + repr(entry_error))
    if len(calls) != 1 or '--child' not in calls[0]['argv']:
        raise AssertionError('Exact child dispatch missing')

    root = a.home / 'cold'
    for name in ('DEPLOYMENT003.json', 'ASSIGNMENT.json', 'JOB_CONFIG.json', 'PACKET_ORIGIN.json',
                 'DEPLOYMENT_STARTED.json', 'CONFIG.json'):
        if not (root / name).is_file():
            raise AssertionError('Prepared file missing: ' + name)
    plan = json.loads((root / 'DEPLOYMENT003.json').read_bytes())
    inheritance_path = root / plan['inheritance']['path']
    if not inheritance_path.is_file():
        raise AssertionError('Inheritance evidence missing')
    if not (a.home / 'PAYLOAD.private.json').is_file():
        raise AssertionError('Private payload missing')
    if (a.home / 'grant_input/access.json').read_bytes() != grant_path.read_bytes():
        raise AssertionError('Grant copy differs')

    inherited = json.loads(inheritance_path.read_bytes())
    if a.skip_bind:
        for name in ('ACTUAL_CONTEXT.json', 'ENTRY_EXIT.json'):
            shutil.copyfile(a.output / name, a.report / name)
        result = dict(status='PREFLIGHT_ENTRY_PASS_BIND_SKIPPED', observed_utc=observed_utc,
                      packet=dict(path=str(a.packet), bytes=a.packet.stat().st_size, sha256=packet_sha),
                      entry_error=entry_error, child_dispatch=calls, boot_id=boot,
                      notebook_uuid=notebook_uuid, inherited=len(inherited['inherited']),
                      scientific_calls=0, provider_calls=0, model_calls=0, native_calls=0,
                      limits=['late binding was not executed in this run', 'fixture mounts are empty',
                              'no model/native/provider call'])
        save(a.report / 'RESULT.json', result)
        print(json.dumps(result, indent=2))
        return

    from .binding import bind
    config = bind(root)
    scope = json.loads((root / 'RECOVERY351_SCOPE.json').read_bytes())
    late = json.loads((root / 'LATE_BINDING.json').read_bytes())
    if (scope['eligible'] != inherited['eligible']
            or scope['unknown'] != inherited['unknown']
            or scope['denominator'] != 384 or scope['cpu_only'] is not False):
        raise AssertionError('Scope partition differs')
    if (scope['budget'] != dict(wall_seconds=36000, controls=351000,
                                physics_steps=17550000, neural_queries=58617)):
        raise AssertionError('Scope budget differs')
    if (config['output'] != 'recovery351_work' or config['terminal_output'] != 'recovery351_terminal'
            or config['closeout_reserve_seconds'] != 1800 or config['stop_grace_seconds'] != 180):
        raise AssertionError('Config boundaries differ')
    if len(config['models']) != 4 or late['scientific_calls'] != 0:
        raise AssertionError('Model/scientific boundary differs')

    for name in ('ACTUAL_CONTEXT.json', 'ENTRY_EXIT.json'):
        shutil.copyfile(a.output / name, a.report / name)
    for name in ('RECOVERY351_SCOPE.json', 'RECOVERY351_CONFIG.json', 'LATE_BINDING.json', 'JOB_CONFIG.json'):
        shutil.copyfile(root / name, a.report / name)

    result = dict(status='PREFLIGHT_PASS_NO_MODEL_NATIVE_PROVIDER_CALL',
                  observed_utc=observed_utc, packet=dict(path=str(a.packet), bytes=a.packet.stat().st_size,
                  sha256=packet_sha), entry_error=entry_error, child_dispatch=calls,
                  boot_id=boot, notebook_uuid=notebook_uuid,
                  scope_sha256=sha(root / 'RECOVERY351_SCOPE.json'),
                  scope_config_sha256=sha(root / 'RECOVERY351_CONFIG.json'),
                  late_binding_sha256=sha(root / 'LATE_BINDING.json'),
                  eligible=len(scope['eligible']), unknown=len(scope['unknown']),
                  inherited=len(inherited['inherited']),
                  models=len(config['models']), scientific_calls=0,
                  provider_calls=0, model_calls=0, native_calls=0,
                  limits=['local fixture mounts are empty; actual Kaggle dataset contents are not verified',
                          'original setup/environment/model restore and worker002 GPU path are not executed',
                          'this is not resource admission or scientific acceptance'])
    save(a.report / 'RESULT.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
