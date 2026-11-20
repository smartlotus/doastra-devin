"""Return closed eval metadata; trajectories, pixels and models stay in provider archives."""
from pathlib import Path
import base64
import gzip
import hashlib
import io
import json
import re

LIMIT = 32768
MAX_RAW = 16 * 1024**2
def allowed(name):
    if name=='work/evaluation/RESTORE_VERIFIED.json':return True
    if name in ('FINAL.json','JOB_EXIT.json','WORKER_EXIT.json','CONFIG.json','CONFIG_DEPLOYED.json','DEPLOYMENT_BINDING.json','work/evaluation/CONTINUATION.json','work/QUALIFICATION_PROVIDER.json',
                'work/QUALIFICATION_UPLOAD_INTENT.json','work/qualification/OPEN.json','work/qualification/RESULT.json','work/evaluation/CONTRACT.json'):
        return True
    return bool(re.fullmatch(r'work/evaluation/episodes/[0-9a-f]{64}/(?:OPEN|OPEN_PROVIDER|OPEN_UPLOAD_INTENT|OPEN_READBACK|RESULT|RESULT_UPLOAD_INTENT|RESULT_READBACK|PROVIDER|COMMIT|ERROR)\.json',name)) or bool(re.fullmatch(
        r'work/(?:attempts|loads)/[0-9a-f]{32}/(?:OPEN|RESULT|ERROR)\.json',name))


def digest(data): return hashlib.sha256(data).hexdigest()


def prepare_source(source, target):
    # Match the already proven 32KiB/32MiB reassembler used by this host.
    from research.pusht_dataset192_export_fix_20261023.bootstrap_packet import prepare as existing
    return existing(source, target)


def prepare(base, target, context):
    base, target = Path(base), Path(target); target.mkdir(exist_ok=False)
    files = []
    for path in sorted(base.rglob('*.json')):
        name = path.relative_to(base).as_posix()
        if not allowed(name): continue
        if path.is_symlink(): raise ValueError('Evidence symlink refused')
        raw = path.read_bytes()
        if len(raw) > 1024**2: raise ValueError('Metadata member exceeds bound')
        files.append(dict(name=name, bytes=len(raw), sha256=digest(raw), data=base64.b64encode(raw).decode('ascii')))
    if not {'FINAL.json', 'JOB_EXIT.json'} <= {f['name'] for f in files}: raise ValueError('Closed receipts required')
    raw = json.dumps(dict(context=context, files=files), sort_keys=True).encode()
    if len(raw) > MAX_RAW: raise ValueError('Evaluation metadata bundle exceeds bound')
    packed = gzip.compress(raw, mtime=0); parts = []
    for index, offset in enumerate(range(0, len(packed), LIMIT)):
        block = packed[offset:offset+LIMIT]; name = 'return_' + str(index).zfill(4) + '.bin'
        (target/name).write_bytes(block)
        parts.append(dict(index=index, name=name, offset=offset, bytes=len(block), sha256=digest(block)))
    value = dict(schema='formal-eval384-suffix.small-return.v1', context=context, raw_bytes=len(raw), raw_sha256=digest(raw),
                 gzip_bytes=len(packed), gzip_sha256=digest(packed), parts=parts)
    (target/'RETURN_MANIFEST.json').write_text(json.dumps(value, indent=2), encoding='utf8')
    return value


def materialize(parts_root, target, expected_context):
    parts_root, target = Path(parts_root), Path(target)
    manifest = json.loads((parts_root/'RETURN_MANIFEST.json').read_bytes())
    if (manifest.get('schema') != 'formal-eval384-suffix.small-return.v1' or manifest['context'] != expected_context
            or not 0 < manifest['raw_bytes'] <= MAX_RAW or not 0 < manifest['gzip_bytes'] <= MAX_RAW
            or not 0 < len(manifest['parts']) <= 512): raise ValueError('Bounded exact return identity required')
    packed = bytearray()
    for index, part in enumerate(manifest['parts']):
        name = 'return_' + str(index).zfill(4) + '.bin'
        if part['index'] != index or part['name'] != name or part['offset'] != len(packed) or not 0 < part['bytes'] <= LIMIT:
            raise ValueError('Return part ordering differs')
        raw = (parts_root/name).read_bytes()
        if len(raw) != part['bytes'] or digest(raw) != part['sha256']: raise ValueError('Return part differs')
        packed.extend(raw)
        if len(packed) > MAX_RAW: raise ValueError('Compressed bound exceeded')
    if len(packed) != manifest['gzip_bytes'] or digest(packed) != manifest['gzip_sha256']: raise ValueError('Full transport differs')
    with gzip.GzipFile(fileobj=io.BytesIO(packed)) as stream: raw = stream.read(MAX_RAW+1)
    if len(raw) != manifest['raw_bytes'] or digest(raw) != manifest['raw_sha256']: raise ValueError('Uncompressed transport differs')
    value = json.loads(raw)
    if value['context'] != expected_context: raise ValueError('Payload context differs')
    files = {}
    for row in value['files']:
        name = row['name']
        if not allowed(name) or name in files: raise ValueError('Unexpected evidence path')
        data = base64.b64decode(row['data'], validate=True)
        if len(data) != row['bytes'] or digest(data) != row['sha256'] or len(data) > 1024**2:
            raise ValueError('Original evidence bytes differ')
        files[name] = data
    if not {'FINAL.json', 'JOB_EXIT.json'} <= set(files): raise ValueError('Closed evidence missing')
    target.mkdir(exist_ok=False)
    for name, data in files.items():
        path = target/name; path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as stream: stream.write(data)
    return dict(context=expected_context, files={name:dict(bytes=len(data), sha256=digest(data)) for name,data in files.items()})
