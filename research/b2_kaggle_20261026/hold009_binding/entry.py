"""VM entry: existing short auth, public late binding, unchanged teacher worker."""
import argparse
import importlib.util
from pathlib import Path
import signal
import binding

def main():
    p=argparse.ArgumentParser()
    for name in ('intent','intent-digest','old-bundle','transport','bootstrap','bootstrap-sha256','private'):
        p.add_argument('--'+name,required=True)
    a=p.parse_args()
    def stop(signum,frame):raise TimeoutError('OWNED_BINDING_TERMINATED')
    signal.signal(signal.SIGTERM,stop)
    for source in (a.intent,a.old_bundle,a.transport,a.bootstrap):
        if not Path(source).resolve().is_relative_to('/kaggle/input'):raise ValueError('READONLY_MOUNT_REQUIRED')
    private=Path(a.private).resolve()
    if private.parent!=Path('/tmp'):raise ValueError('PRIVATE_NOT_PUBLISHED_OUTPUT')
    intent=binding.validate_intent(binding.read(a.intent))
    if binding.digest(intent)!=a.intent_digest:raise ValueError('INTENT_DIGEST')
    if binding.sha(a.transport)!=binding.TRANSPORT_SHA or binding.sha(a.bootstrap)!=a.bootstrap_sha256:
        raise ValueError('ORIGINAL_TRANSPORT_OR_ROOT_BOOTSTRAP_IDENTITY')
    old=binding.load_old(a.old_bundle)
    spec=importlib.util.spec_from_file_location('hold009_existing_transport',a.transport)
    transport=importlib.util.module_from_spec(spec);spec.loader.exec_module(transport)
    # Original ShortAuth validates scope/expiry; no refresh/export. Token never logged.
    api=transport.DriveAPI(transport.ShortAuth(a.bootstrap))
    try:binding.execute(old,intent,api,private)
    except BaseException:
        raise SystemExit('HOLD009_FAILED_NO_REPLAY; inspect sanitized private accounting') from None

if __name__=='__main__':main()
