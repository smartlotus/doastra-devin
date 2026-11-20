"""Bounded fresh-session account usage GET; never wraps allocation or release."""
import json
import time
from datetime import datetime,timezone
from pathlib import Path
from requests.exceptions import ReadTimeout,SSLError


def retryable(error):
    if isinstance(error,ReadTimeout):return True
    if not isinstance(error,SSLError):return False
    message=str(error).upper()
    return 'DECRYPTION_FAILED_OR_BAD_RECORD_MAC' in message and 'CERTIFICATE_VERIFY_FAILED' not in message


def fetch(factory,check_access,event):
    for attempt in (1,2):
        check_access();client=None;started=time.monotonic()
        try:
            client=factory()
            result=client.get_consumption_user_info()
            event(dict(attempt=attempt,status='GET_PASS',elapsed_seconds=time.monotonic()-started))
            return result
        except Exception as error:
            event(dict(attempt=attempt,status='GET_FAILED',error_type=type(error).__name__,elapsed_seconds=time.monotonic()-started))
            if attempt==2 or not retryable(error):raise
        finally:
            if client is not None:client.session.close()


def install(client,credential_path,event):
    from research.pusht_dataset192_export_fix_20261023 import transport_put_v4 as transport
    from scripts.colab_maintenance_20261021.runtime.windows_account_v1 import make_client
    path=Path(credential_path)
    def credentials():
        value=json.loads(path.read_bytes())
        expiry=datetime.fromisoformat(value['expiry'].replace('Z','+00:00'))
        if expiry.tzinfo is None:expiry=expiry.replace(tzinfo=timezone.utc)
        if expiry.timestamp()<=time.time()+900 or not value.get('token'):
            raise ValueError('Existing SDK credential reserve insufficient; no implicit refresh')
        return value
    def factory():
        info=credentials()
        session=transport.plain_session()
        try:
            # Fixed access token only. This session has no OAuth refresh behavior.
            session.headers['Authorization']='Bearer '+info['token']
            return make_client(http_session=session,allow_post=False)
        except BaseException:
            session.close();raise
    client.get_consumption_user_info=lambda:fetch(factory,credentials,event)
