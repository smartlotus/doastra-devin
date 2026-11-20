"""Opt-in Windows binding for the installed official Colab account Client.

No CLI control actions, shared store setup, proxy edits, login or WSL bridge.
Default transport is account GET only. Passing allow_post does not grant
admission: an original owner still supplies the existing lifecycle admission.
"""
import hashlib
import json
import logging
from pathlib import Path
import sys
from urllib.parse import urlsplit

ROOT=Path(__file__).resolve().parents[3]
SDK_SITE=ROOT/'.runtime/colab_cli_20261020/venv/lib/python3.12/site-packages'
SDK_SHA='af6cb28c96ac9dc3d1d1a0a7587ad87acc8e0eed36b63de301ce4b9f026755b1'


def load_sdk(site=SDK_SITE,expected_sha=SDK_SHA):
    if sys.platform!='win32':raise RuntimeError('This opt-in binding is Windows only')
    # Native dependencies must resolve to Windows before adding pure SDK source.
    import requests,pydantic,filelock
    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import AuthorizedSession
    site=Path(site).resolve();source=site/'colab_cli/client.py'
    if hashlib.sha256(source.read_bytes()).hexdigest()!=expected_sha:
        raise ValueError('Installed official SDK identity differs')
    if str(site) not in sys.path:sys.path.append(str(site))
    import colab_cli.client as sdk
    if Path(sdk.__file__).resolve()!=source:raise ValueError('A different SDK was already imported')
    return sdk,Credentials,AuthorizedSession


class AccountTransport:
    """Bounded SDK HTTP only; session authentication stays private in memory."""
    def __init__(self,session,allow_post=False):
        self.session,self.allow_post=session,allow_post

    def request(self,method,url,**kwargs):
        parsed=urlsplit(url);method=method.upper();path=parsed.path
        valid_path=path in ('/tun/m/assign','/tun/m/assignments','/tun/m/ccu-info') or (
            path.startswith('/tun/m/unassign/') and len(path)>len('/tun/m/unassign/'))
        if parsed.scheme!='https' or parsed.netloc!='colab.research.google.com' or not valid_path:
            raise ValueError('Only installed SDK account endpoint routes allowed')
        if method not in ('GET','POST') or (method=='POST' and (
                not self.allow_post or not (path=='/tun/m/assign' or path.startswith('/tun/m/unassign/')))):
            raise ValueError('Control POST disabled or unsupported')
        kwargs['timeout']=(5,20)
        return self.session.request(method,url,**kwargs)

    def close(self):
        self.session.close()


def make_client(credential_path=None,*,http_session=None,allow_post=False,site=SDK_SITE,expected_sha=SDK_SHA):
    """No network until a Client method is called; no credential file writes.

    http_session is the explicit local HTTP-stub seam. Production uses the
    exact existing private credential_path chosen by its original owner.
    """
    sdk,Credentials,AuthorizedSession=load_sdk(site,expected_sha)
    if http_session is None:
        if credential_path is None:raise ValueError('Explicit existing credential source required')
        info=json.loads(Path(credential_path).read_text(encoding='utf-8-sig'))
        creds=Credentials.from_authorized_user_info(info)
        http_session=AuthorizedSession(creds,refresh_timeout=20,max_refresh_attempts=0)
    logger=logging.getLogger('doastra.windows_account_v1')
    logger.setLevel(logging.WARNING);logger.propagate=False
    if not logger.handlers:logger.addHandler(logging.NullHandler())
    return sdk.Client(sdk.Prod(),AccountTransport(http_session,allow_post),logger=logger)


def readonly_snapshot(client):
    """Only account assignments and usage; excludes proxy URLs and credentials."""
    values=client.list_assignments();usage=client.get_consumption_user_info()
    return dict(assignment_count=len(values),assignments=[dict(endpoint=x.endpoint,
        accelerator=x.accelerator.value) for x in values],
        paid_compute_units_balance=float(usage.paid_compute_units_balance),
        consumption_rate_hourly=float(usage.consumption_rate_hourly))
