"""Standard-library copies of original single-save/absence boundaries; no fixed legacy ref."""

from contextlib import contextmanager

# Source: research/can_kaggle_20261026/runtime012_stage/root_actions.py

def absent(api,kind,target):
    token=None;seen=set()
    for unused in range(12):
        response=(api.dataset_list_with_response if kind=='dataset' else api.kernels_list_with_response)(mine=True,page_token=token,page_size=100)
        if response is None:raise ValueError('Own provider inventory unavailable')
        rows=response.datasets if kind=='dataset' else response.kernels
        if any(row.ref.removeprefix('/code/')==target for row in rows or []):raise ValueError('Identity exists; reconcile, never create replacement')
        token=response.next_page_token
        if not token:return
        if token in seen:raise ValueError('Inventory cursor repeated')
        seen.add(token)
    raise ValueError('Own inventory exceeds bounded scope')

# Source: research/b1_remaining_kaggle_20261025/reference_dispatch.py

@contextmanager
def single_save_transport(client):
    """Bound only this fresh SDK client's SaveKernel HTTP send, not global requests."""
    http=client.http_client();session=http._session
    if session is None:raise ValueError('Entered SDK client required')
    if http._verbose:raise ValueError('Verbose HTTP output forbidden')
    expected=http._get_request_url('kernels.KernelsApiService','SaveKernel')
    for adapter in session.adapters.values():
        if adapter.max_retries.total not in (0,False):raise ValueError('HTTP retries must be disabled')
    original=session.send;sent=False
    def send(prepared,**settings):
        nonlocal sent
        if sent or prepared.method!='POST' or prepared.url!=expected:
            raise ValueError('Exactly one SaveKernel HTTP send allowed')
        sent=True
        settings.update(allow_redirects=False,timeout=(15,90))
        response=original(prepared,**settings)
        if 300<=response.status_code<400:raise RuntimeError('Redirect refused; reconcile unknown save')
        return response
    session.send=send
    try:yield
    finally:session.send=original
