"""One-process, one-owned-host DNS correction; original TLS and CLI scope stay."""
from pathlib import Path
import importlib.util
import io
import json
import os
import re
import runpy
import socket
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[3]
REPORT=ROOT/'reports/branch3_can_r2_20261020/file_entry_v1'
HOST='8080-m-s-kkb-usc1b1-3su5t8c9k9bdj-b.us-central1-1.prod.colab.dev'
IP='34.144.254.29'


def redact(text):
    return re.sub(r'colab-runtime-proxy-token=[^&\s\"\x27()]+','colab-runtime-proxy-token=[REDACTED]',text)


def main():
    binding=json.loads((REPORT/'CPU_BINDING.json').read_text())
    if binding['endpoint']!='m-s-kkb-usc1b1-3su5t8c9k9bdj':raise RuntimeError('Wrong DNS revision endpoint')
    if time.time()>binding['allocation_epoch']+900:raise RuntimeError('Expired CPU lease')
    invocation=REPORT/('TRANSPORT_INVOCATION_'+str(time.time_ns()));invocation.mkdir()
    (invocation/'REQUEST.json').write_text(json.dumps(dict(args=sys.argv[1:],pid=os.getpid(),epoch=time.time(),
           endpoint=binding['endpoint'],resolver_scope='This process and this one hostname only; original Host/TLS certificate validation retained'),indent=2)+'\n')
    original=socket.getaddrinfo
    def resolve(host,port,*a,**kw):
        return original(IP if host==HOST else host,port,*a,**kw)
    socket.getaddrinfo=resolve
    stdout,stderr=sys.stdout,sys.stderr;out,err=io.StringIO(),io.StringIO();sys.stdout=out;sys.stderr=err
    status='EXIT_NORMAL';error=None
    try:
        # Reuse the unchanged scoped official adapter, not another allocation path.
        sys.argv.insert(1,'--file-entry-v1')
        spec=importlib.util.spec_from_file_location('owned_can_cli',ROOT/'extensions/can_r2/scripts/cli.py')
        cli=importlib.util.module_from_spec(spec);spec.loader.exec_module(cli)
        if sys.argv[1:2]==['exec']:
            state=cli.configure();session=state.get_session(cli.SESSION)
            session.session_id=None;state.store.add(session)  # New client, same kernel/VM.
        cli.main()
    except BaseException as exc:
        status='EXIT_EXCEPTION';error=redact(traceback.format_exc())
    finally:
        socket.getaddrinfo=original;sys.stdout=stdout;sys.stderr=stderr
        clean_out,clean_err=redact(out.getvalue()),redact(err.getvalue())
        (invocation/'stdout.txt').write_text(clean_out)
        (invocation/'stderr.txt').write_text(clean_err)
        (invocation/'EXIT.json').write_text(json.dumps(dict(status=status,epoch=time.time(),error=error),indent=2)+'\n')
        stdout.write(clean_out);stderr.write(clean_err)
        if error:stderr.write(error)
    if error:raise SystemExit(1)


if __name__=='__main__':main()
