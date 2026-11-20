"""Production continuation generation launch003 for ACT recovery351.

Reuses the already published and full-byte-verified input002 packet; mints one fresh
short grant as its own private dataset; freezes the real GPU assignment against the
live local host. Provider writes are executed only by the root agent.

Note: launch.py binds STATE-derived default arguments at import time, so every call
here passes its state path explicitly after patching the module globals.
"""
import argparse
import json
import os
import uuid
from pathlib import Path

from research.pusht_formal_act_20261024.portable_unit.manifest import read
from research.act_continuation_20261027.recovery351.deployment003_launch import launch as L

ROOT = L.ROOT
PRIOR_STATE = ROOT / 'reports/act_continuation_20261027/recovery351/deployment003/launch002'
STATE = ROOT / 'reports/act_continuation_20261027/recovery351/deployment003/launch003'
PRIVATE = ROOT / '.runtime/act_continuation_20261027/recovery351/deployment003/launch003'
GRANT_DS = 'lotus30/act-recovery351-grant002'
GRANT_ACTIVE = GRANT_DS
KERNEL = 'lotus30/act-recovery351-native-20261027'
KERNEL_ACTIVE = KERNEL


def save(path, value):
    path = Path(path)
    if path.exists():
        raise FileExistsError('Refusing overwrite: ' + str(path))
    L.durable_new(path, value)


def patch():
    L.STATE = STATE
    L.PRIVATE = PRIVATE
    L.HOST_DIR = PRIVATE / 'host001'
    L.GRANT_DS = GRANT_ACTIVE
    L.KERNEL = KERNEL_ACTIVE


def configure(generation, kernel=None, grant_ds=None):
    global STATE, PRIVATE, KERNEL_ACTIVE, GRANT_ACTIVE
    STATE = ROOT / 'reports/act_continuation_20261027/recovery351/deployment003' / generation
    PRIVATE = ROOT / '.runtime/act_continuation_20261027/recovery351/deployment003' / generation
    KERNEL_ACTIVE = kernel or KERNEL
    GRANT_ACTIVE = grant_ds or GRANT_DS
    patch()


def successor(source_state=STATE, source_private=PRIVATE, target_state=None,
              target_private=None, kernel=None, grant_ds=None, fresh_grant=False):
    """Start a new generation; the old claim and audit stay retained, never replayed."""
    target_state = target_state or ROOT / (
        'reports/act_continuation_20261027/recovery351/deployment003/launch004')
    target_private = target_private or ROOT / (
        '.runtime/act_continuation_20261027/recovery351/deployment003/launch004')
    require_not(target_state.exists() or target_private.exists(),
                'Fresh successor state/private required')
    prior = read(source_state / 'PLAN.json')
    carried = ['input_publish/INTENT.json', 'input_publish/READBACK.json']
    if not fresh_grant:
        carried += ['grant_publish/INTENT.json', 'grant_publish/READBACK.json',
                    'GRANT_IDENTITY.json']
    for name in carried:
        if not (source_state / name).is_file():
            raise ValueError('Successor requires ' + name)
    if fresh_grant:
        if not grant_ds:
            raise ValueError('Fresh grant successor requires its dataset id')
        grant_dataset = grant_ds
    else:
        access = source_private / 'grant/upload/access.json'
        if not access.is_file():
            raise ValueError('Successor requires the staged grant')
        if read(source_state / 'GRANT_IDENTITY.json') != dict(
                file=L.stream_row(access),
                expires_at_epoch=read(access)['expires_at_epoch']):
            raise ValueError('Staged grant differs from its identity')
        grant_dataset = prior['grant_dataset']
    target_state.mkdir(parents=True)
    (target_private / 'grant/upload').mkdir(parents=True, mode=0o700)
    for name in carried:
        (target_state / Path(name).parent).mkdir(exist_ok=True)
        save(target_state / name, read(source_state / name))
    if fresh_grant:
        save(target_private / 'grant/upload/dataset-metadata.json',
             dict(id=grant_dataset, title=grant_dataset.split('/')[1],
                  licenses=[dict(name='other')]))
    else:
        copied = target_private / 'grant/upload/access.json'
        fd = os.open(copied, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, 'wb') as stream:
            stream.write(access.read_bytes())
    value = dict(prior, state=str(target_state.relative_to(ROOT)),
                 private=str(target_private.relative_to(ROOT)),
                 kernel=kernel or prior['kernel'], grant_dataset=grant_dataset,
                 inputs=prior['inputs'][:-1] + [grant_dataset + '/1'])
    save(target_state / 'PLAN.json', value)
    return dict(status='SUCCESSOR_PREPARED_NO_PROVIDER_CALL',
                kernel=value['kernel'], grant_dataset=grant_dataset,
                fresh_grant=fresh_grant)


def prepare(state=None, private=None):
    state = state or STATE
    private = private or PRIVATE
    L.STATE, L.PRIVATE = state, private
    L.HOST_DIR = private / 'host001'
    L.GRANT_DS, L.KERNEL = GRANT_DS, KERNEL
    require_not(state.exists() or private.exists(), 'Fresh launch003 state/private required')
    prior = read(PRIOR_STATE / 'PLAN.json')
    input_rb = read(PRIOR_STATE / 'input_publish/READBACK.json')
    input_intent = read(PRIOR_STATE / 'input_publish/INTENT.json')
    if input_rb['status'] != 'PRIVATE_VERSION1_FULL_BYTES_VERIFIED':
        raise ValueError('Prior packet readback not verified')
    if input_rb['ref'] != prior['input_dataset'] + '/1':
        raise ValueError('Prior packet ref differs')
    packet = L.stream_row(L.PACKET)
    if packet != prior['packet']:
        raise ValueError('Published packet bytes changed on disk')
    state.mkdir(parents=True)
    private.mkdir(parents=True)
    (private / 'grant/upload').mkdir(parents=True, mode=0o700)
    save(private / 'grant/upload/dataset-metadata.json',
         dict(id=GRANT_DS, title=GRANT_DS.split('/')[1], licenses=[dict(name='other')]))
    (state / 'input_publish').mkdir()
    for name, value in (('INTENT.json', input_intent), ('READBACK.json', input_rb)):
        save(state / 'input_publish' / name, value)
    value = dict(prior, state=str(state.relative_to(ROOT)),
                 private=str(private.relative_to(ROOT)), grant_dataset=GRANT_DS,
                 inputs=[prior['inputs'][0], prior['inputs'][1],
                         prior['input_dataset'] + '/1', GRANT_DS + '/1'])
    save(state / 'PLAN.json', value)
    return dict(status='LAUNCH003_PREPARED_NO_PROVIDER_CALL', packet=packet,
                grant_dataset=GRANT_DS, kernel=KERNEL)


def stage_grant():
    patch()
    return L.stage_grant(STATE / 'GRANT_ACCESS_AUDIT.json')


def publish_grant():
    patch()
    from research.kaggle_adapter_20261024.account import authenticated_api
    return L.publish_grant(authenticated_api())


def reconcile_grant():
    patch()
    from research.kaggle_adapter_20261024.account import authenticated_api
    return L.reconcile_grant(authenticated_api())


def quota():
    patch()
    return L.quota(STATE / 'QUOTA001.json')


def freeze():
    patch()
    return L.freeze(STATE / 'QUOTA001.json', gpu=True)


def host_prepare():
    patch()
    return L.host_prepare()


def host_launch():
    patch()
    return L.host_launch()


def host_observe():
    patch()
    return L.host_observe()


def submit():
    patch()
    from research.kaggle_adapter_20261024.account import authenticated_api
    return L.submit(authenticated_api(), gpu=True)


def observe():
    patch()
    from research.kaggle_adapter_20261024.account import authenticated_api
    from research.b1_exposure_screen_20261025.provider_readback import code_identity
    api = authenticated_api()
    submission = read(STATE / 'save/SUBMISSION.json')
    frozen = read(STATE / 'FROZEN.json')
    live = api.kernels_status(submission['ref']).to_dict()
    out = STATE / ('observation_' + uuid.uuid4().hex)
    out.mkdir()
    save(out / 'STATUS.private.json', live)
    return dict(status=live.get('status'), kernel_id=submission['kernel_id'],
                ref=submission['ref'], frozen=dict(ref=frozen['ref'], cap=frozen['cap_seconds']))


def require_not(condition, message):
    if condition:
        raise ValueError(message)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['prepare', 'successor', 'stage-grant', 'publish-grant',
                                       'reconcile-grant', 'quota', 'freeze', 'host-prepare',
                                       'host-launch', 'host-observe', 'submit', 'observe'])
    p.add_argument('--generation', default='launch003')
    p.add_argument('--source-generation', default='launch003')
    p.add_argument('--kernel', default=KERNEL)
    p.add_argument('--grant-dataset', default=GRANT_DS)
    p.add_argument('--fresh-grant', action='store_true')
    a = p.parse_args()
    if a.command == 'successor':
        reports = ROOT / 'reports/act_continuation_20261027/recovery351/deployment003'
        runtime = ROOT / '.runtime/act_continuation_20261027/recovery351/deployment003'
        result = successor(reports / a.source_generation, runtime / a.source_generation,
                           reports / a.generation, runtime / a.generation, kernel=a.kernel,
                           grant_ds=a.grant_dataset, fresh_grant=a.fresh_grant)
    else:
        configure(a.generation, a.kernel, a.grant_dataset)
        result = {'prepare': prepare, 'stage-grant': stage_grant,
                  'publish-grant': publish_grant, 'reconcile-grant': reconcile_grant,
                  'quota': quota, 'freeze': freeze, 'host-prepare': host_prepare,
                  'host-launch': host_launch, 'host-observe': host_observe,
                  'submit': submit, 'observe': observe}[a.command]()
    print(json.dumps(result))


if __name__ == '__main__':
    main()
