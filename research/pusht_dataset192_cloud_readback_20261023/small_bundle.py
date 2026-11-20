"""Tiny verified result transport; never carries arrays or the complete data TAR."""
from pathlib import Path
import base64
import gzip
import hashlib
import io
import json

LIMIT = 8192
MAX_RAW = 4 * 1024 * 1024
ALLOWED = {'FINAL.json', 'JOB_EXIT.json', 'SCIENTIFIC_METADATA/manifest.json',
           'SCIENTIFIC_METADATA/ADMISSION_RECEIPT.json', 'FAILURE.json'}
ALLOWED |= {'SCIENTIFIC_METADATA/PART_' + str(index).zfill(4) + '.json' for index in range(1, 42)}


def digest(data): return hashlib.sha256(data).hexdigest()


def prepare_source(source, target):
    """Use the qualified reassembler, with smaller valid chunks for host IO."""
    source, target = Path(source), Path(target); target.mkdir(exist_ok=False)
    raw = source.read_bytes()
    if not 0 < len(raw) <= MAX_RAW: raise ValueError('Reader source packet bound exceeded')
    packed = gzip.compress(raw, compresslevel=6, mtime=0); parts = []
    for index, offset in enumerate(range(0, len(packed), LIMIT)):
        block = packed[offset:offset+LIMIT]; name = 'SOURCE_PACKET.gz.part' + str(index).zfill(3)
        (target/name).write_bytes(block)
        parts.append(dict(index=index, name=name, offset=offset, bytes=len(block), sha256=digest(block)))
    value = dict(schema='data192.bootstrap.gzip32k.v1', raw_bytes=len(raw), raw_sha256=digest(raw),
                 gzip_bytes=len(packed), gzip_sha256=digest(packed), parts=parts)
    (target/'SOURCE_PACKET_UPLOAD.json').write_text(json.dumps(value, indent=2), encoding='utf8')
    return value


def prepare(base, target, context):
    base, target = Path(base), Path(target)
    target.mkdir(exist_ok=False)
    files = []
    for name in sorted(ALLOWED):
        path = base / name
        if path.is_file():
            raw = path.read_bytes()
            if len(raw) > 1024 * 1024: raise ValueError('Small metadata size exceeded')
            files.append(dict(name=name, bytes=len(raw), sha256=digest(raw),
                              data=base64.b64encode(raw).decode('ascii')))
    if not {'FINAL.json', 'JOB_EXIT.json'} <= {f['name'] for f in files}:
        raise ValueError('Closed job receipts required')
    raw = json.dumps(dict(context=context, files=files), sort_keys=True).encode()
    if len(raw) > MAX_RAW: raise ValueError('Small return bundle exceeded')
    packed = gzip.compress(raw, mtime=0)
    parts = []
    for index, offset in enumerate(range(0, len(packed), LIMIT)):
        value = packed[offset:offset+LIMIT]; name = 'return_' + str(index).zfill(4) + '.bin'
        (target/name).write_bytes(value)
        parts.append(dict(index=index, name=name, offset=offset, bytes=len(value), sha256=digest(value)))
    manifest = dict(schema='data192.small-return.v1', context=context, raw_bytes=len(raw),
                    raw_sha256=digest(raw), gzip_bytes=len(packed), gzip_sha256=digest(packed), parts=parts)
    (target/'RETURN_MANIFEST.json').write_text(json.dumps(manifest, indent=2), encoding='utf8')
    return manifest


def materialize(parts_root, target, expected_context):
    parts_root, target = Path(parts_root), Path(target)
    manifest = json.loads((parts_root/'RETURN_MANIFEST.json').read_bytes())
    if (manifest.get('schema') != 'data192.small-return.v1' or manifest['context'] != expected_context
            or not 0 < manifest['raw_bytes'] <= MAX_RAW or not 0 < manifest['gzip_bytes'] <= MAX_RAW):
        raise ValueError('Exact bounded return identity required')
    packed = bytearray(); offset = 0
    for index, part in enumerate(manifest['parts']):
        name = 'return_' + str(index).zfill(4) + '.bin'
        if (part['index'] != index or part['name'] != name or part['offset'] != offset
                or not 0 < part['bytes'] <= LIMIT): raise ValueError('Return part sequence differs')
        data = (parts_root/name).read_bytes()
        if len(data) != part['bytes'] or digest(data) != part['sha256']:
            raise ValueError('Return part identity differs')
        packed.extend(data); offset += len(data)
        if offset > MAX_RAW: raise ValueError('Return compressed bound exceeded')
    if len(packed) != manifest['gzip_bytes'] or digest(packed) != manifest['gzip_sha256']:
        raise ValueError('Complete return transport differs')
    with gzip.GzipFile(fileobj=io.BytesIO(packed)) as stream:
        raw = stream.read(MAX_RAW+1)
    if len(raw) != manifest['raw_bytes'] or digest(raw) != manifest['raw_sha256']:
        raise ValueError('Complete uncompressed return differs')
    payload = json.loads(raw)
    if payload['context'] != expected_context: raise ValueError('Return context differs')
    values = {}; total = 0
    for row in payload['files']:
        if row['name'] not in ALLOWED or row['name'] in values:
            raise ValueError('Unexpected or duplicate metadata name')
        data = base64.b64decode(row['data'], validate=True); total += len(data)
        if (len(data) != row['bytes'] or digest(data) != row['sha256']
                or len(data) > 1024*1024 or total > MAX_RAW):
            raise ValueError('Original metadata identity differs')
        values[row['name']] = data
    if not {'FINAL.json', 'JOB_EXIT.json'} <= set(values): raise ValueError('Missing terminal receipts')
    target.mkdir(exist_ok=False)
    for name, data in values.items():
        path = target/name; path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as stream: stream.write(data)
    return dict(files={name: dict(bytes=len(data), sha256=digest(data)) for name, data in values.items()},
                context=expected_context)
