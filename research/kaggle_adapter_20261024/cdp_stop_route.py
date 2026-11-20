"""CDP stop-route controller for the user's Chrome (remote debugging port).

This is the live control-connection integration the dispatch boundary
requires. ``verify_stop_route`` opens a fresh bridge to the browser,
requires an authenticated Kaggle page context and returns an observation
dict; it raises whenever the control connection is absent. ``stop_session``
is the emergency executor for a running kernel: it first extracts the live
``kernelSessionId`` from the kernel page and cancels through the public
API (release.py), falling back to the verified active-events UI path.

The controller never reads cookies and never restarts the browser; all
page actions use the page's own logged-in session.
"""
import json
import re
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BRIDGE = ROOT / 'tools' / 'cdp_bridge.cjs'
PORT_FILE = Path(r'C:/Users/28389/AppData/Local/Google/Chrome/User Data/DevToolsActivePort')
AUTH_PROBE_KERNEL = ('lotus30', 'act-formal36-expanded-036')  # existing private kernel
CREATE_TAB_TIMEOUT = 60.0


class ControlUnavailable(RuntimeError):
    """The user's Chrome control connection is not currently usable."""


SERVICE_STATE = ROOT / '.runtime/kaggle_adapter_20261024/cdp_service.json'


class ServiceClient:
    """Token-authenticated client for the persistent tools/cdp_service.cjs.

    Chrome's debug port admits only one live browser WebSocket (new
    connections wait for a user approval click), so one long-lived service
    holds that connection and every project caller multiplexes through it.
    """

    def __init__(self):
        import socket
        if not SERVICE_STATE.exists():
            raise ControlUnavailable('CDP service state missing; start tools/cdp_service.cjs')
        try:
            state = json.loads(SERVICE_STATE.read_text(encoding='utf-8'))
        except (OSError, ValueError) as error:
            raise ControlUnavailable(f'CDP service state unreadable: {error}') from error
        if not state.get('alive'):
            raise ControlUnavailable(f"CDP service not alive: {state.get('reason')}")
        try:
            self._socket = socket.create_connection(('127.0.0.1', int(state['port'])), timeout=10)
        except OSError as error:
            raise ControlUnavailable(f'CDP service unreachable: {error}') from error
        self._token = state['token']
        self._next_id = 0
        self._file = self._socket.makefile('r', encoding='utf-8')

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        try:
            self._file.close()
        except OSError:
            pass
        try:
            self._socket.close()
        except OSError:
            pass
        return False

    def call(self, method, params=None, session_id=None, timeout=70.0):
        self._next_id += 1
        request_id = self._next_id
        payload = {'token': self._token, 'id': request_id, 'method': method}
        if params is not None:
            payload['params'] = params
        if session_id is not None:
            payload['sessionId'] = session_id
        self._socket.settimeout(timeout)
        try:
            self._socket.sendall((json.dumps(payload) + '\n').encode('utf-8'))
        except OSError as error:
            raise ControlUnavailable(f'service pipe broken: {error}') from error
        while True:
            line = self._file.readline()
            if not line:
                raise ControlUnavailable('CDP service connection closed')
            message = json.loads(line)
            if message.get('id') != request_id:
                continue
            if 'error' in message:
                raise ControlUnavailable(f'CDP {method} failed: {message["error"]}')
            return message['result']


class Bridge:
    """Line-JSON client for tools/cdp_bridge.cjs (browser-level CDP)."""

    def __init__(self, executable=('node',)):
        self._proc = None
        self._executable = executable
        self._next_id = 0

    def __enter__(self):
        if not PORT_FILE.exists():
            raise ControlUnavailable('DevToolsActivePort missing; browser debugging port absent')
        try:
            self._proc = subprocess.Popen(
                [*self._executable, str(BRIDGE)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                text=True, encoding='utf-8', bufsize=1, cwd=str(ROOT))
        except OSError as error:
            raise ControlUnavailable(f'bridge spawn failed: {error}') from error
        return self

    def __exit__(self, *exc):
        if self._proc is not None:
            try:
                self._proc.stdin.close()
            except OSError:
                pass
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        return False

    def call(self, method, params=None, session_id=None, timeout=70.0):
        self._next_id += 1
        request_id = self._next_id
        payload = {'id': request_id, 'method': method}
        if params is not None:
            payload['params'] = params
        if session_id is not None:
            payload['sessionId'] = session_id
        try:
            self._proc.stdin.write(json.dumps(payload) + '\n')
            self._proc.stdin.flush()
        except OSError as error:
            raise ControlUnavailable(f'bridge pipe broken: {error}') from error
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ControlUnavailable(f'bridge response timeout: {method}')
            line = self._proc.stdout.readline()
            if not line:
                raise ControlUnavailable('bridge exited before responding')
            message = json.loads(line)
            if message.get('fatal'):
                raise ControlUnavailable(f'bridge fatal: {message["fatal"]}')
            if message.get('id') != request_id:
                continue
            if 'error' in message:
                raise ControlUnavailable(f'CDP {method} failed: {message["error"]}')
            return message['result']


def _page_evaluate(bridge, session_id, expression, await_promise=True):
    result = bridge.call('Runtime.evaluate', {
        'expression': expression, 'awaitPromise': await_promise, 'returnByValue': True,
    }, session_id=session_id)
    if result.get('exceptionDetails'):
        detail = json.dumps(result['exceptionDetails'].get('exception') or
                            result['exceptionDetails'])[:200]
        raise ControlUnavailable(f'page evaluation raised: {detail}')
    return (result.get('result') or {}).get('value')


def _wait_page_ready(bridge, session_id, url=None, deadline_seconds=150.0):
    """Wait for a real Kaggle page; transient CDP timeouts and SSL error
    pages are retried with re-navigation inside the bounded deadline."""
    deadline = time.monotonic() + deadline_seconds
    last = None
    last_navigate = 0.0
    while time.monotonic() < deadline:
        try:
            state = _page_evaluate(bridge, session_id,
                'JSON.stringify({ready:document.readyState,href:location.href})',
                await_promise=False)
            last = json.loads(state) if state else {}
            if last.get('ready') == 'complete' and \
                    str(last.get('href', '')).startswith('https://www.kaggle.com/'):
                return True
        except ControlUnavailable as error:
            # A stalled page under a flaky network can exceed the per-call
            # CDP timeout; that is transient until the wall deadline.
            if 'CDP timeout' not in str(error):
                raise
        except Exception:
            pass
        if url and time.monotonic() - last_navigate > 25.0:
            last_navigate = time.monotonic()
            try:
                bridge.call('Page.navigate', {'url': url}, session_id=session_id)
            except ControlUnavailable:
                pass
        time.sleep(3.0)
    raise ControlUnavailable(
        f'Kaggle page did not reach readyState complete: {json.dumps(last)}')


def _kaggle_targets(bridge):
    infos = bridge.call('Target.getTargets').get('targetInfos', [])
    return [t for t in infos if t.get('type') == 'page'
            and str(t.get('url', '')).startswith('https://www.kaggle.com/')]


def _authenticated_page_probe(bridge, session_id, user_name, kernel_slug):
    """Prove the browser session can view the user's private kernel.

    Kaggle's /api/v1 endpoints answer cookie sessions with 401 by design, so
    authentication is proven by the private page itself rendering for the
    owner (no sign-in redirect, owner name present); the fetch status is
    recorded for diagnostics only.
    """
    expression = (
        '(async()=>{const out={url:location.href,title:document.title,'
        'body_has_owner:document.body.innerHTML.indexOf("' + user_name + '")>=0};'
        'try{const r=await fetch("/api/v1/kernels/status?userName=' + user_name
        + '&kernelSlug=' + kernel_slug + '",{credentials:"include"});'
        'out.fetch_http=r.status}catch(e){out.fetch_error=String(e)}'
        'return JSON.stringify(out)})()'
    )
    value = _page_evaluate(bridge, session_id, expression)
    if not value:
        raise ControlUnavailable('authenticated probe returned nothing')
    probe = json.loads(value)
    url = str(probe.get('url', ''))
    on_kernel_page = (url.startswith('https://www.kaggle.com/code/')
                      and 'signin' not in url and 'account' not in url)
    if not on_kernel_page or not probe.get('title') or not probe.get('body_has_owner'):
        raise ControlUnavailable(
            f'browser session cannot view private kernel: {json.dumps(probe)[:200]}')
    return probe


def probe_control(bridge=None):
    """Prove a live, authenticated Chrome control connection right now.

    Prefers an existing Kaggle tab; otherwise opens a temporary one and
    closes it afterwards. Accepts an already-open bridge so one approved
    connection can serve verification, dispatch and any stop together.
    Raises ControlUnavailable on any gap.
    """
    def _probe(bridge):
        url = f'https://www.kaggle.com/code/{AUTH_PROBE_KERNEL[0]}/{AUTH_PROBE_KERNEL[1]}'
        last_error = None
        for attempt in range(3):
            created = bridge.call('Target.createTarget', {'url': url})
            try:
                attached = bridge.call('Target.attachToTarget',
                                       {'targetId': created['targetId'], 'flatten': True})
                session_id = attached['sessionId']
                _wait_page_ready(bridge, session_id, url=url)
                probe = _authenticated_page_probe(bridge, session_id, *AUTH_PROBE_KERNEL)
                return {
                    'control': 'chrome-cdp-remote-debugging',
                    'port_file': str(PORT_FILE),
                    'tab_target_id': created['targetId'],
                    'temporary_tab': True,
                    'attempt': attempt + 1,
                    'auth_page_title': probe['title'],
                    'auth_page_url': probe['url'],
                    'auth_body_has_owner': probe['body_has_owner'],
                    'auth_fetch_diagnostics': probe.get('fetch_http', probe.get('fetch_error')),
                }
            except ControlUnavailable as error:
                last_error = error
            finally:
                try:
                    bridge.call('Target.closeTarget', {'targetId': created['targetId']})
                except ControlUnavailable:
                    pass
        raise ControlUnavailable(f'authenticated probe failed after retries: {last_error}')
    if bridge is not None:
        return _probe(bridge)
    with Bridge() as opened:
        return _probe(opened)


def verify_stop_route(slug, notebook_sha256, bridge=None):
    """Dispatch-boundary callback: live control check, or raise."""
    observation = probe_control(bridge)
    observation.update({
        'bound_ref': slug,
        'bound_notebook_sha256': notebook_sha256,
        'stop_method': 'live kernelSessionId extraction then API CancelKernelSession; '
                       'fallback active-events UI Stop Session',
        'release_verification': 'provider status + typed quota reserved drop, release.py receipt',
    })
    return observation


def extract_session_id(bridge, session_id):
    """Read the live kernelSessionId embedded in an open kernel page."""
    value = _page_evaluate(bridge, session_id,
        'document.documentElement.outerHTML.match(/"kernelSessionId"\\s*:\\s*(\\d+)/)'
        '&&document.documentElement.outerHTML.match(/"kernelSessionId"\\s*:\\s*(\\d+)/)[1]',
        await_promise=False)
    if not value or not value.isdigit():
        return None
    return int(value)


def stop_session(slug, bridge=None):
    """Emergency stop for a running kernel; returns a receipt dict.

    Opens a dedicated tab on the kernel page, extracts the live session id
    and cancels through the public API; if the id cannot be extracted the
    DOM fallback clicks the active-events Stop Session control. The caller
    must independently verify release (status + quota).
    """
    user_name, kernel_slug = slug.split('/')

    def _stop(bridge):
        created = bridge.call('Target.createTarget', {
            'url': f'https://www.kaggle.com/code/{user_name}/{kernel_slug}'})
        try:
            attached = bridge.call('Target.attachToTarget',
                                   {'targetId': created['targetId'], 'flatten': True})
            session_id = attached['sessionId']
            _wait_page_ready(bridge, session_id)
            session_kernel = extract_session_id(bridge, session_id)
            receipt = {'control': 'chrome-cdp-remote-debugging', 'ref': slug,
                       'kernel_session_id': session_kernel, 'ui_fallback_used': False}
            if session_kernel is not None:
                from research.kaggle_adapter_20261024.release import cancel_exact_session
                from research.kaggle_adapter_20261024.account import authenticated_api
                receipt['api_cancel'] = cancel_exact_session(
                    authenticated_api(), session_kernel, kernel_id=None)
                return receipt
            stopped = _ui_stop_active_events(bridge, session_id)
            receipt['ui_fallback_used'] = True
            receipt['ui_stop_observation'] = stopped
            return receipt
        finally:
            try:
                bridge.call('Target.closeTarget', {'targetId': created['targetId']})
            except ControlUnavailable:
                pass
    if bridge is not None:
        return _stop(bridge)
    with Bridge() as opened:
        return _stop(opened)


def _ui_stop_active_events(bridge, session_id):
    """Best-effort active-events Stop Session DOM automation.

    Selectors target the current Kaggle notebook header; every miss is
    reported instead of guessed. Only exercised on a live running kernel.
    """
    expression = (
        '(async()=>{'
        'const byText=(sel,text)=>[...document.querySelectorAll(sel)]'
        '.find(e=>e.textContent.trim().toLowerCase().includes(text));'
        'let events=byText("button, a", "active events");'
        'if(!events) return JSON.stringify({clicked:false,reason:"active-events control missing"});'
        'events.click();'
        'await new Promise(r=>setTimeout(r,1500));'
        'let stop=byText("button, li, a", "stop session");'
        'if(!stop){const menus=[...document.querySelectorAll("[aria-haspopup=true],[aria-expanded]")];'
        'for(const m of menus){m.click();await new Promise(r=>setTimeout(r,600));'
        'stop=byText("button, li, a", "stop session");if(stop)break;}}'
        'if(!stop) return JSON.stringify({clicked:false,reason:"stop-session control missing"});'
        'stop.click();'
        'await new Promise(r=>setTimeout(r,1000));'
        'const confirm=byText("button", "stop");'
        'if(confirm){confirm.click();await new Promise(r=>setTimeout(r,800));}'
        'return JSON.stringify({clicked:true});'
        '})()'
    )
    value = _page_evaluate(bridge, session_id, expression)
    return json.loads(value) if value else {'clicked': False, 'reason': 'no evaluation result'}


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Chrome CDP stop-route controller')
    parser.add_argument('action', choices=['probe'])
    parser.add_argument('--transport', choices=['service', 'bridge'], default='service')
    args = parser.parse_args()
    if args.transport == 'service':
        with ServiceClient() as transport:
            print(json.dumps(probe_control(transport), ensure_ascii=False, indent=2))
    else:
        print(json.dumps(probe_control(), ensure_ascii=False, indent=2))
