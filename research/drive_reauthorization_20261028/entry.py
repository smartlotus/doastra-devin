"""Fresh bounded Google consent using original project OAuth; no old-token replacement."""
import importlib.util
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'reports/act_time_kaggle_20261026/revision007_launch/source_closure001/drive_transport.py'
SOURCE_SHA = '442887732886fdaa2477aee965194407ab91d961fcb87fa8c7f4e73a9e360bb1'


def main():
    if sys.platform != 'linux':
        raise RuntimeError('Use existing project WSL Python')
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SOURCE_SHA:
        raise ValueError('Original OAuth implementation changed')
    spec = importlib.util.spec_from_file_location('original_project_oauth', SOURCE)
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    mode = original.read(original.PRIVATE/'login.json')['consent_mode_declared']
    if mode not in ('testing','production','internal'):
        raise ValueError('Original declared consent mode missing')
    target = ROOT/'.runtime/drive_transport_20261021/reauthorization022/private'
    if target.exists():
        raise FileExistsError('Existing authorization attempt retained; inspect before retry')
    os.umask(0o077)
    target.mkdir(parents=True,mode=0o700)
    sys.path.insert(0,str(ROOT))
    from scripts.colab_maintenance_20261021.runtime.capture import protect
    protect(target)
    # Original login checks exact scopes and refresh token, with a 300s callback limit.
    result = original.LocalAuth(private=target).login(original.PRIVATE/'client_secret.json',mode)
    print(json.dumps(dict(result, old_credentials_unchanged=True,
        activation_status='NEW_PROFILE_SAVED_IDENTITY_AND_STORAGE_VERIFICATION_REQUIRED')))


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        print(json.dumps({'status':'REAUTH_NOT_COMPLETED','error_type':type(error).__name__}))
        raise SystemExit(1)
