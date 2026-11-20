"""Clean-process entry for the immutable cloud026 packet; no provider secrets logged."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tarfile
import time

ARCHIVE = '718a716d6e42ee7573ac02798513c9b331ae6303eb51aaa8bf77f4c2b41d6482'
OWNER = 'f792a9685a86cb576e801c0878625160e2b0a608efed87fcc33271f2ebdd8509'
PACKET = 'bfe34eb6101ba5bbd82640f040efb3f0401aa7ee9b135af8594d689ef5b0541a'

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def read(path):
    return json.loads(Path(path).read_bytes())

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def validate(bundle, digest):
    bundle = Path(bundle).resolve(strict=True)
    if sha(bundle/'BUNDLE.json') != digest:
        raise ValueError('Bundle manifest changed')
    m = read(bundle/'BUNDLE.json')
    for name, row in m['files'].items():
        if Path(name).name != name or name in ('.', '..'):
            raise ValueError('Flat input required')
        p = bundle/name
        if p.stat().st_size != row['bytes'] or sha(p) != row['sha256']:
            raise ValueError('Mounted input bytes differ: '+name)
    if sha(bundle/'source026.tar') != ARCHIVE or sha(bundle/'owner027_adapter.py') != OWNER:
        raise ValueError('Frozen source identity differs')
    c = read(bundle/'CONTRACT.json')
    if not time.time() < c['restore_deadline_epoch'] < c['stop_new_native_epoch'] < m['exit_deadline_epoch'] < c['sync_deadline_epoch'] < c['release_trigger_epoch'] < c['hard_deadline_epoch']:
        raise ValueError('Original absolute windows exhausted or invalid')
    token = read(bundle/'short_token.json')
    if (set(token) != {'access_token', 'expires_at_epoch', 'scopes'} or not token['access_token']
        or token['expires_at_epoch'] <= c['hard_deadline_epoch']+60
        or token['expires_at_epoch'] != m['token_expires_at_epoch']
        or not {'https://www.googleapis.com/auth/drive.readonly','https://www.googleapis.com/auth/drive.file'} <= set(token['scopes'])):
        raise ValueError('Access-only token must cover original hard boundary plus guard')
    return m, c

def execute(bundle, digest):
    bundle = Path(bundle).resolve(strict=True)
    if sys.platform != 'linux' or not bundle.is_relative_to('/kaggle/input'):
        raise ValueError('Real Linux Kaggle input mount required')
    m, c = validate(bundle, digest)
    packet = Path('/kaggle/working/can_packet003_dispatch032')
    packet.mkdir(exist_ok=False)
    with tarfile.open(bundle/'source026.tar') as tar:
        names = set()
        for member in tar.getmembers():
            p = Path(member.name)
            if not member.isfile() or p.is_absolute() or '..' in p.parts or member.name in names:
                raise ValueError('Unsafe or duplicate packet member')
            names.add(member.name)
        tar.extractall(packet, filter='data')
    if sha(packet/'PACKET.json') != PACKET:
        raise ValueError('Packet manifest differs')
    for name, row in read(packet/'PACKET.json')['files'].items():
        if sha(packet/name) != row['sha256'] or (packet/name).stat().st_size != row['bytes']:
            raise ValueError('Packet payload changed')
    sys.path.insert(0, str(packet/'source'))
    from research.can_kaggle_20261026.cloud026 import bootstrap
    transport_path = packet/'source'/c['storage']['source_file']
    if sha(transport_path) != c['storage']['source_sha256']:
        raise ValueError('Original Drive transport differs')
    namespace = packet/'DRIVE_NAMESPACE_CAN.json'
    if sha(namespace) != c['storage']['namespace_sha256']:
        raise ValueError('Original namespace differs')
    transport = load('can_original_transport032', transport_path)
    owner = load('can_owner027', bundle/'owner027_adapter.py')
    os.environ['CAN_ACCESS_TOKEN_FILE'] = str(bundle/'short_token.json')
    api = transport.DriveAPI(transport.ShortAuth(str(bundle/'short_token.json')))
    return bootstrap.execute(packet=packet, packet_sha256=PACKET,
        contract_path=bundle/'CONTRACT.json', contract_sha256=sha(bundle/'CONTRACT.json'),
        grant_path=bundle/'GRANT.json', grant_sha256=sha(bundle/'GRANT.json'),
        restore_config_path=bundle/'RESTORE_CONFIG.json', restore_config_sha256=sha(bundle/'RESTORE_CONFIG.json'),
        api=api, release_controller=owner.RemoteVMController(api, read(namespace)['parent_id']),
        exit_deadline_epoch=m['exit_deadline_epoch'])

if __name__ == '__main__':
    try:
        result = execute(sys.argv[1], sys.argv[2])
        print(json.dumps(result))
    except BaseException as exc:
        # No traceback may expose a token-bearing third-party exception.
        print(json.dumps({'status':'DISPATCH032_FAILED_NO_REPLAY','error_type':type(exc).__name__}))
        sys.exit(1)
