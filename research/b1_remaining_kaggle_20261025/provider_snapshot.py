"""Read-only SDK bridge, runnable in the existing Kaggle-only environment."""
import argparse
import json
import re
import time
import os


def read_retry(action, *, sleep=time.sleep):
    """Retry only transient read transport failures, within the caller's timeout."""
    from requests.exceptions import ConnectionError, Timeout, HTTPError
    for attempt in range(3):
        try:
            return action()
        except (ConnectionError, Timeout, HTTPError) as error:
            if isinstance(error, HTTPError) and getattr(error.response, 'status_code', None) not in (429, 502, 503, 504):
                raise
            if attempt == 2:
                raise
            sleep(2 * (attempt + 1))


def sdk_read(api, method, request=None):
    """Fresh short read connection, matching the previously verified recovery path."""
    def once():
        with api.build_kaggle_client() as client:
            http=client.http_client();http._init_session()
            http._session.headers.update({'Connection':'close','Accept-Encoding':'identity'})
            send=http._session.send
            def bounded_send(prepared, **kwargs):
                kwargs['timeout']=(15,30)
                return send(prepared,**kwargs)
            http._session.send=bounded_send
            if os.name=='nt':
                from .windows_read_transport import send as native_read
                http._session.send=native_read
            call=getattr(client.kernels.kernels_api_client,method)
            return call(request) if request is not None else call()
    return read_retry(once)


def snapshot(ref):
    if not re.fullmatch(r'lotus30/[a-z0-9][a-z0-9-]*',ref):
        raise ValueError('Exact account/ref required')
    from research.kaggle_adapter_20261024.account import authenticated_api
    api=authenticated_api()
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest, ApiGetKernelSessionStatusRequest
    request=ApiGetKernelRequest();request.user_name='lotus30';request.kernel_slug=ref.split('/')[1]
    def source():
        return sdk_read(api,'get_kernel',request).to_dict()
    status_request=ApiGetKernelSessionStatusRequest()
    status_request.user_name='lotus30';status_request.kernel_slug=ref.split('/')[1]
    before=source()
    status=sdk_read(api,'get_kernel_session_status',status_request).to_dict()
    after=source()
    return dict(before=before,status=status,after=after)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--ref',required=True)
    args=parser.parse_args()
    try:print(json.dumps(snapshot(args.ref)))
    except Exception as error:
        print(json.dumps({'error_type':type(error).__name__}))
        raise SystemExit(1)


if __name__=='__main__':main()
