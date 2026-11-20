"""Exactly one private input publication; ambiguity never triggers recreation."""
import contextlib
import io
import json
import os
import stat
import tempfile
import traceback
from research.can_kaggle_20261026.prepare_live035 import BASE, INPUT
from research.can_kaggle_20261026.dispatch032 import root_actions as a
from research.can_kaggle_20261026.dispatch032.provider_compat import absent
from research.kaggle_adapter_20261024.account import authenticated_api


def main():
    stage = a.check(BASE / 'stage')
    operation = BASE / 'publish'
    if operation.exists():
        raise FileExistsError('Original publication exists; reconcile only')
    # Refuse unsupported DrvFS permissions before authentication or any API call.
    # Windows uses the already protected per-user BASE ACL; POSIX requires 0700.
    if hasattr(os, 'geteuid'):
        info = BASE.lstat()
        if stat.S_ISLNK(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise PermissionError('Project upload directory lacks private POSIX permissions')
    api = authenticated_api()
    absent(api, 'dataset', INPUT)
    operation.mkdir()
    a.save(operation / 'INTENT.json', dict(ref=INPUT, private=True, version=1,
        staging_sha256=a.sha(BASE / 'stage/STAGING.json'), automatic_replay=False))
    original = api.with_retry
    def once(function, *args, **kwargs):
        if getattr(function, '__name__', '') == 'create_dataset':
            return original(function, max_retries=1)
        return original(function, *args, **kwargs)
    api.with_retry = once
    (operation / 'temporary').mkdir()
    previous_temp = tempfile.tempdir
    tempfile.tempdir = str(operation / 'temporary')
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            response = api.dataset_create_new(str(BASE / 'stage/input'), public=False,
                quiet=True, convert_to_csv=False, dir_mode='skip').to_dict()
        a.save(operation / 'RESPONSE.json', response)
        print(json.dumps(dict(status='CREATE_RETURNED_REQUIRES_FULL_READBACK', ref=INPUT)))
    except BaseException as error:
        # Exception messages can contain signed upload URLs; retain code locations
        # without arguments, locals, source lines, or credential-bearing messages.
        frames = [dict(file=os.path.basename(frame.filename), line=frame.lineno,
                       function=frame.name) for frame in traceback.extract_tb(error.__traceback__)]
        result = dict(status='UNKNOWN_RECONCILE_NO_REPLAY', error_type=type(error).__name__,
                      phase='DATASET_CREATE_OR_UPLOAD', traceback_locations=frames)
        a.save(operation / 'ERROR.json', result)
        print(json.dumps(result))
    finally:
        api.with_retry = original
        tempfile.tempdir = previous_temp


if __name__ == '__main__':
    main()
