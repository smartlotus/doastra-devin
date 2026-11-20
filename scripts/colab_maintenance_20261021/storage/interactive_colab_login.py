"""Visible manual login using the installed official Colab CLI OAuth module.

Full native CLI imports termios on Windows. This bounded auth-only entry uses
that exact installed SDK's official copy/paste flow and account GET, no VM.
Credentials/codes/authorization URLs are never written to public status.
"""
import argparse
import builtins
import ctypes
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import sys
import time
import traceback
import uuid

ROOT = Path(__file__).resolve().parents[3]
REPORT = ROOT/'reports/colab_maintenance_20261021/storage'
SITE = ROOT/'.runtime/colab_cli_20261020/venv/lib/python3.12/site-packages'


def write_status(path, value):
    tmp = path.with_name('.'+path.name+'.'+uuid.uuid4().hex+'.pending')
    with tmp.open('x', encoding='utf8') as stream:
        json.dump(value, stream, indent=2); stream.write('\n')
        stream.flush(); os.fsync(stream.fileno())
    os.replace(tmp, path)


def dependencies():
    # Resolve native Windows dependencies first, then the already installed SDK.
    import requests, pydantic, filelock
    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import AuthorizedSession
    if str(SITE) not in sys.path: sys.path.append(str(SITE))
    from colab_cli import auth
    return auth


def check_existing():
    source=ROOT/'scripts/colab_maintenance_20261021/runtime/windows_account_v1.py'
    spec=importlib.util.spec_from_file_location('existing_account_read',source)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    client=module.make_client(ROOT/'.runtime/colab_cli_20261020/private/token.json')
    try:
        snapshot=module.readonly_snapshot(client)
        return dict(status='EXISTING_PUBLIC_SDK_ACCOUNT_GET_PASS',
            assignment_count=snapshot['assignment_count'],
            paid_compute_units_balance=snapshot['paid_compute_units_balance'],
            observed_at_utc=datetime.now(timezone.utc).isoformat(),
            credential_file_written=False, login_attempts=0, VM_calls=0)
    finally: client.session.close()


def interactive(private, status_path):
    if os.name!='nt':raise ValueError('Run in the requested visible Windows console')
    private=Path(private).resolve()
    private.relative_to((REPORT/'.private').resolve())
    if not private.is_dir() or (private/'token.json').exists():
        raise ValueError('New verified isolated private directory required; preserve previous login')
    if not sys.stdin.isatty():raise ValueError('Interactive visible console required; no piped codes')
    kernel=ctypes.windll.kernel32;kernel.SetConsoleTitleW('Colab CLI - isolated manual authorization')
    kernel.GetConsoleWindow.restype=ctypes.c_void_p
    hwnd=kernel.GetConsoleWindow()
    user=ctypes.windll.user32;user.IsWindowVisible.argtypes=[ctypes.c_void_p]
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf8',errors='replace')
    if hasattr(sys.stderr,'reconfigure'):sys.stderr.reconfigure(encoding='utf8',errors='replace')
    state=dict(schema='doastra.storage.visible_colab_login.v1',
        observed_at_utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),
        private_credential_path=(private/'token.json').relative_to(ROOT).as_posix(),
        stage='INITIALIZING_OFFICIAL_AUTH',credential_values_logged=False,
        shared_credentials_written=False,VM_calls=0,account_changed_globally=False,
        console_attached=bool(hwnd),console_window_visible=bool(hwnd and user.IsWindowVisible(hwnd)))
    write_status(status_path,state)
    original_input=builtins.input
    def manual_input(prompt=''):
        if 'Enter the authorization code:' not in prompt:
            raise RuntimeError('Unexpected interactive prompt refused')
        # Official _run_remote_flow prints its new authorization URL immediately
        # before this call. Do not capture URL or user code in a status/log.
        state.update(stage='WAITING_USER_AUTHORIZATION_CODE',
            official_fresh_URL_printed_in_console=True,waiting_since_epoch=time.time())
        write_status(status_path,state)
        value=original_input(prompt)
        state.update(stage='USER_CODE_SUBMITTED_TO_OFFICIAL_FLOW',waiting_for_user=False)
        write_status(status_path,state)
        return value
    try:
        auth=dependencies()
        logging.disable(logging.CRITICAL)
        auth.TOKEN_CONFIG_PATH=str(private/'token.json')
        state['official_auth_source_sha256']=hashlib.sha256((SITE/'colab_cli/auth.py').read_bytes()).hexdigest()
        write_status(status_path,state)
        print('Official Colab CLI copy/paste authorization (isolated credentials).',flush=True)
        print('Copy the Google URL below into your browser, then paste the code ONLY here.',flush=True)
        print('No VM is created. Existing shared credentials stay unchanged.\n',flush=True)
        builtins.input=manual_input
        session=auth.get_credentials(config_path=str(private/'use_packaged_official_oauth_config.json'),
                                     provider=auth.AuthProvider.OAUTH2)
        builtins.input=original_input
        state.update(stage='VERIFYING_ISOLATED_ACCOUNT_GET',waiting_for_user=False)
        write_status(status_path,state)
        from colab_cli.client import Client,Prod
        request=session.request
        def bounded(method,url,**kwargs):
            if method.upper()!='GET' or not url.startswith('https://colab.research.google.com/'):
                raise ValueError('This manual entry only verifies official account GET')
            kwargs['timeout']=(5,20);return request(method,url,**kwargs)
        session.request=bounded
        client=Client(Prod(),session)
        values=client.list_assignments();usage=client.get_consumption_user_info()
        state.update(stage='ISOLATED_LOGIN_COMPLETE_ACCOUNT_GET_VERIFIED',
            assignment_count=len(values),paid_compute_units_balance=float(usage.paid_compute_units_balance),
            completed_at_utc=datetime.now(timezone.utc).isoformat())
        write_status(status_path,state);session.close()
        print('\nLogin and account verification succeeded.',flush=True)
        print('Credentials saved only in: '+str(private/'token.json'),flush=True)
    except BaseException as error:
        builtins.input=original_input
        data=traceback.format_exc().encode()
        with (private/'login_error.txt').open('xb') as stream:
            stream.write(data);stream.flush();os.fsync(stream.fileno())
        state.update(stage='INTERACTIVE_LOGIN_NOT_COMPLETED',error_type=type(error).__name__,
            waiting_for_user=False,raw_error_private=True)
        write_status(status_path,state)
        print('\nLogin did not complete. Error type: '+type(error).__name__,flush=True)
        print('Private error details retained locally; do not paste codes/tokens into chat.',flush=True)
    finally:
        builtins.input=original_input
        try: original_input('\nPress Enter to close this isolated login window...')
        except (EOFError,KeyboardInterrupt): pass


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check-existing',action='store_true')
    p.add_argument('--private',type=Path)
    p.add_argument('--status',type=Path)
    a=p.parse_args()
    if a.check_existing:
        try: value=check_existing()
        except Exception as error:value=dict(status='EXISTING_ACCOUNT_GET_NOT_CONFIRMED',error_type=type(error).__name__,login_attempts=0,VM_calls=0)
        print(json.dumps(value));raise SystemExit(0 if value['status'].endswith('_PASS') else 1)
    if a.private is None or a.status is None:p.error('Explicit new private and public status paths required')
    interactive(a.private,a.status)
