"""Process-local Colab CLI Drive timing/trace adapter; never edits site-packages.

Only use in a NEW owner-approved CLI process, not on another owner's busy kernel.
It does not create a VM, change OAuth scopes/authuser, acknowledge human consent,
open a browser, or claim to fix the unresolved HTTP400 cause.
"""
import ast
from contextlib import contextmanager
from urllib.parse import urlsplit


class PropagationHttpFailure(RuntimeError):
    """Stage/status only; no provider body, credential, or authorization URI."""


def timing_plan(auth_seconds, propagation_seconds, execution_margin_seconds,
                release_seconds, remaining_lease_seconds):
    values = (auth_seconds, propagation_seconds, execution_margin_seconds,
              release_seconds, remaining_lease_seconds)
    if any(type(x) is not int or x <= 0 for x in values):
        raise ValueError('Explicit positive integer timing bounds required')
    remote = auth_seconds + propagation_seconds
    outer = remote + execution_margin_seconds
    if outer + release_seconds > remaining_lease_seconds:
        raise ValueError('Insufficient remaining original lease for auth and closeout')
    return {'human_wait_seconds':auth_seconds, 'remote_timeout_ms':remote*1000,
            'outer_timeout_seconds':outer, 'release_reserve_seconds':release_seconds}


def mount_code(code, path, timeout_ms):
    if path != '/content/drive' or type(timeout_ms) is not int or timeout_ms <= 0:
        raise ValueError('Only declared Drive path and positive timeout supported')
    tree = ast.parse(code)
    if len(tree.body) != 2:
        raise ValueError('Unexpected automation code; do not rewrite it')
    imp, expression = tree.body
    if not (isinstance(imp, ast.ImportFrom) and imp.module == 'google.colab'
            and len(imp.names)==1 and imp.names[0].name=='drive' and imp.names[0].asname is None
            and isinstance(expression, ast.Expr) and isinstance(expression.value, ast.Call)):
        raise ValueError('Expected exact upstream Drive import and mount')
    call = expression.value
    if not (isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name)
            and call.func.value.id=='drive' and call.func.attr=='mount' and len(call.args)==1
            and isinstance(call.args[0], ast.Constant) and call.args[0].value==path):
        raise ValueError('Unexpected mount call')
    if call.keywords:
        if len(call.keywords)!=1 or call.keywords[0].arg!='timeout_ms' or not isinstance(call.keywords[0].value,ast.Constant) or call.keywords[0].value.value!=timeout_ms:
            raise ValueError('Existing mount options differ; explicit revision required')
    else:
        call.keywords.append(ast.keyword(arg='timeout_ms',value=ast.Constant(value=timeout_ms)))
    return ast.unparse(ast.fix_missing_locations(tree))


def validate_proxy_binding(endpoint, candidate_url, inventory_url):
    """Inventory provenance/freshness is still checked by the original owner."""
    if not isinstance(endpoint,str) or not endpoint or candidate_url != inventory_url:
        raise ValueError('Exact official endpoint/URL binding required')
    value = urlsplit(candidate_url)
    if (value.scheme!='https' or value.username or value.password or value.fragment
            or value.query or not value.hostname or not value.hostname.endswith('.colab.dev')):
        raise ValueError('Unexpected official runtime origin')
    # Both historical prod.colab.dev and current prod.r.colab.dev are possible.
    # Never guess an alternative URL or loosen the exact inventory comparison.
    return candidate_url


class TraceCredentials:
    def __init__(self, original, trace, clock):
        self.original, self.trace, self.clock = original, trace, clock

    def __getattr__(self,name):
        return getattr(self.original,name)

    def request(self, method, url, **kwargs):
        params = kwargs.get('params') or {}
        stage = ('GET' if method=='GET' else
                 'DRYRUN_POST' if params.get('dryrun')=='true' else 'FINAL_POST')
        started = self.clock()
        try:
            result = self.original.request(method,url,**kwargs)
        except Exception as error:
            self.trace.append({'stage':stage,'elapsed_seconds':self.clock()-started,
                               'error_type':type(error).__name__})
            raise PropagationHttpFailure(stage+': '+type(error).__name__) from None
        status = getattr(result,'status_code',getattr(result,'status',None))
        self.trace.append({'stage':stage,'elapsed_seconds':self.clock()-started,'http_status':status})
        if status != 200:
            raise PropagationHttpFailure(stage+': HTTP '+str(status))
        return result


@contextmanager
def isolated_adapter(automation, plan, trace, clock):
    """Caller owns its single CLI process and all existing lease/consent guards."""
    run, get = automation.run_automation, automation.get_credentials
    def wrapped_run(name, op, code, allow_stdin=False, path=None, timeout=None):
        if op != 'drivemount':
            return run(name,op,code,allow_stdin=allow_stdin,path=path,timeout=timeout)
        rewritten = mount_code(code,path,plan['remote_timeout_ms'])
        return run(name,op,rewritten,allow_stdin=allow_stdin,path=path,
                   timeout=plan['outer_timeout_seconds'])
    def wrapped_credentials(*args,**kwargs):
        return TraceCredentials(get(*args,**kwargs),trace,clock)
    automation.run_automation, automation.get_credentials = wrapped_run, wrapped_credentials
    try:
        yield
    finally:
        automation.run_automation, automation.get_credentials = run, get
