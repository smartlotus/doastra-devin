"""Bounded CPU handshake diagnostic for ACT recovery351.

Reuses the published recovery351 packet and grant datasets, the production
launcher's freeze/host/submit helpers, and a CPU-only Kaggle kernel.  It checks
the local host CONFIRM/READY, packet mount/unpack, late binding, exact runtime
startup, first access-exchange boundary and terminal records without consuming
GPU quota or the full 351-case assignment.
"""
import argparse
import json
import os
import shutil
import time
import uuid
from pathlib import Path

from research.pusht_formal_act_20261024.portable_unit.manifest import read
from research.pusht_formal_eval_20261024.ledger import file_sha
from research.act_continuation_20261027.recovery351.deployment003_launch import launch as L

ROOT = L.ROOT
PROD_STATE = ROOT / 'reports/act_continuation_20261027/recovery351/deployment003/launch002'
PROD_PRIVATE = ROOT / '.runtime/act_continuation_20261027/recovery351/deployment003/launch002'
DIAG_STATE = ROOT / 'reports/act_continuation_20261027/recovery351/deployment003/handshake001'
DIAG_PRIVATE = ROOT / '.runtime/act_continuation_20261027/recovery351/deployment003/handshake001'
DIAG_KERNEL = 'lotus30/act-recovery351-handshake-cpu2-20261027'
DIAG_CAP = 7200


def require(value, message):
    if not value:
        raise ValueError(message)


def save(path, value):
    path = Path(path)
    if path.exists():
        raise FileExistsError('Refusing overwrite: ' + str(path))
    L.durable_new(path, value)


def patch():
    L.STATE = DIAG_STATE
    L.PRIVATE = DIAG_PRIVATE
    L.HOST_DIR = DIAG_PRIVATE / 'host001'
    L.KERNEL = DIAG_KERNEL
    L.CAP = DIAG_CAP


def prepare():
    require(PROD_STATE.joinpath('PLAN.json').is_file(), 'Production launch002 plan required')
    require(PROD_STATE.joinpath('input_publish/READBACK.json').is_file(), 'Packet readback required')
    require(PROD_STATE.joinpath('grant_publish/READBACK.json').is_file(), 'Grant readback required')
    require(PROD_STATE.joinpath('GRANT_IDENTITY.json').is_file(), 'Grant identity required')
    require(PROD_PRIVATE.joinpath('grant/upload/access.json').is_file(), 'Staged grant access required')
    require(not DIAG_STATE.exists() and not DIAG_PRIVATE.exists(), 'Fresh handshake state/private required')
    DIAG_STATE.mkdir(parents=True)
    DIAG_PRIVATE.mkdir(parents=True)
    prod = read(PROD_STATE / 'PLAN.json')
    diag = dict(prod, kernel=DIAG_KERNEL, cap_seconds=DIAG_CAP,
                state=str(DIAG_STATE.relative_to(ROOT)),
                private=str(DIAG_PRIVATE.relative_to(ROOT)))
    save(DIAG_STATE / 'PLAN.json', diag)
    for name in ('input_publish', 'grant_publish'):
        (DIAG_STATE / name).mkdir()
        for member in ('READBACK.json', 'INTENT.json'):
            shutil.copyfile(PROD_STATE / name / member,
                            DIAG_STATE / name / member)
    shutil.copyfile(PROD_STATE / 'GRANT_IDENTITY.json', DIAG_STATE / 'GRANT_IDENTITY.json')
    target = DIAG_PRIVATE / 'grant/upload/access.json'
    target.parent.mkdir(parents=True)
    shutil.copyfile(PROD_PRIVATE / 'grant/upload/access.json', target)
    os.chmod(target, 0o600)
    access = read(target)
    require(set(access) == {'access_token', 'expires_at_epoch', 'scopes'} and
            access['expires_at_epoch'] > time.time() + 2400, 'Fresh diagnostic grant required')
    observation = dict(schema='ACT_RECOVERY351_HANDSHAKE_OBSERVATION',
                       kind='CPU_KERNEL_HANDSHAKE_DIAGNOSTIC', observed_epoch=time.time(),
                       gpu_quota_not_consumed=True, scientific_assignment=False,
                       provider_observation='KAGGLE_CPU_KERNEL_ONLY')
    save(DIAG_STATE / 'CPU_OBSERVATION.json', observation)
    quota = dict(status='ACT_RECOVERY351_TIME_QUOTA_VERIFIED_ADMISSION_PENDING',
                 kind='CPU_HANDSHAKE_DIAGNOSTIC', provider_verified=False,
                 time_quota_verified=True, provider_admission='CPU_HANDSHAKE_DIAGNOSTIC',
                 concurrent_slot='CPU_KERNEL_NO_GPU', observed_epoch=time.time(),
                 chosen_cap_seconds=DIAG_CAP,
                 quota_seconds=dict(time_used=0.0, time_reserved=0.0,
                                    total_time_allowed=float(DIAG_CAP)),
                 remaining_seconds=float(DIAG_CAP + 600), allocated=False,
                 automatic_replay=False)
    save(DIAG_STATE / 'QUOTA001.json', quota)
    return dict(status='HANDSHAKE_PREPARED_NO_PROVIDER_CALL',
                kernel=DIAG_KERNEL, cap_seconds=DIAG_CAP,
                packet=prod['packet'], input_dataset=prod['input_dataset'],
                grant_dataset=prod['grant_dataset'])


def freeze():
    patch()
    return L.freeze(DIAG_STATE / 'QUOTA001.json', gpu=False)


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
    return L.submit(authenticated_api(), gpu=False)


def observe():
    patch()
    from research.kaggle_adapter_20261024.account import authenticated_api
    from research.b1_remaining_kaggle_20261025.session_termination_probe import sdk_snapshot
    from research.b1_exposure_screen_20261025.provider_readback import code_identity
    api = authenticated_api()
    submission = read(DIAG_STATE / 'save/SUBMISSION.json')
    frozen = read(DIAG_STATE / 'FROZEN.json')
    view = sdk_snapshot(api, submission)
    for side in ('before', 'after'):
        m = view[side]['metadata']
        require(m['id'] == submission['kernel_id'] and
                m['currentVersionNumber'] == 1 and
                m['ref'].removeprefix('/code/') == DIAG_KERNEL and
                m.get('isPrivate') is True and m.get('enableInternet') is True and
                m.get('enableGpu') is not True, 'Actual CPU source/identity differs')
        require(code_identity(json.loads(view[side]['blob']['source'])) ==
                code_identity(read(DIAG_STATE / 'notebook.ipynb')),
                'Actual notebook source differs')
    out = DIAG_STATE / ('observation_' + uuid.uuid4().hex)
    out.mkdir()
    save(out / 'SNAPSHOT.private.json', view)
    result = dict(status=view['status']['status'], source_verified=True,
                  submission=submission, gpu=False,
                  scientific_assignment=False)
    save(out / 'RESULT.json', result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['prepare', 'freeze', 'host-prepare',
                                       'host-launch', 'host-observe', 'submit', 'observe'])
    a = p.parse_args()
    result = {'prepare': prepare, 'freeze': freeze, 'host-prepare': host_prepare,
              'host-launch': host_launch, 'host-observe': host_observe,
              'submit': submit, 'observe': observe}[a.command]()
    print(json.dumps(result))


if __name__ == '__main__':
    main()
