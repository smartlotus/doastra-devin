"""Native TLS for three Kaggle read RPCs; no mutation endpoint is allowed."""
import subprocess
from urllib.parse import urlsplit

READ_PATHS=frozenset('/v1/kernels.KernelsApiService/'+name for name in
    ('GetKernel','GetKernelSessionStatus','GetAcceleratorQuotaStatistics'))


def quote(value):
    return '"'+value.replace('\\','\\\\').replace('"','\\"').replace('\r','\\r').replace('\n','\\n')+'"'


def send(prepared, **kwargs):
    from requests import Response
    from requests.exceptions import ConnectionError
    url=urlsplit(prepared.url)
    if (prepared.method!='POST' or url.scheme!='https' or url.netloc!='api.kaggle.com'
            or url.path not in READ_PATHS or url.query or url.fragment):
        raise ValueError('Only the three exact read RPCs may use native TLS')
    body=prepared.body or ''
    if isinstance(body,bytes):body=body.decode('utf-8')
    config=['url = '+quote(prepared.url),'request = "POST"','data = '+quote(body)]
    for key,value in prepared.headers.items():
        if key.lower() not in ('content-length','connection','accept-encoding'):
            config.append('header = '+quote(key+': '+value))
    config.extend(['header = "Accept-Encoding: identity"','header = "Connection: close"'])
    # Credentials remain in memory/stdin; neither command line nor logs contain them.
    result=subprocess.run(['curl.exe','--config','-','--silent','--show-error',
        '--proto','=https','--connect-timeout','15','--max-time','30',
        '--max-filesize','16777216','--write-out','\n%{http_code}'],
        input=('\n'.join(config)+'\n').encode(),capture_output=True,timeout=35)
    if result.returncode:raise ConnectionError('Native read transport exit '+str(result.returncode))
    payload,code=result.stdout.rsplit(b'\n',1)
    response=Response();response.status_code=int(code);response._content=payload
    response.encoding='utf-8';response.url=prepared.url;response.request=prepared
    return response
