"""Copy only immutable cohort metadata to this new VM; never run native code."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import socket
import tarfile
import time

CONTRACT = 'a9136da136ec8dea2672a883b9018f76687210217d4296aca45c5e81e39530be'
SOURCE = Path('/content/drive/MyDrive/doastra_round2/mainline_pusht/cohort_a9136da136ec8dea/collection')
OUTPUT = Path('/content/pusht_mainline_reconcile_20261021')


def readback(source=SOURCE, output=OUTPUT):
    started = time.monotonic()
    if not source.is_dir():
        raise FileNotFoundError('Original cohort directory missing; never recreate it')
    output.mkdir(exist_ok=False)
    names = {'STATE.json', 'FINAL_RESULT.json', 'OWNER.json', 'OWNER_EXIT.json',
             'ATTEMPT_MANIFEST.json', 'SELECTION_24_96.json', 'STOP'}
    paths = [source / name for name in sorted(names) if (source / name).is_file()]
    for pattern in ('root_*.COMMITTED.json', 'root_*.OPENED.json', 'RECONCILED_ATTEMPTS_*.json'):
        paths.extend(sorted(source.glob(pattern)))
    if len(paths) > 512:
        raise RuntimeError('Readback metadata file bound exceeded')
    total = 0
    inventory = []
    archive_metadata = []
    for path in paths:
        if time.monotonic() - started > 300:
            raise TimeoutError('Readback wall bound')
        size = path.stat().st_size
        if size > 8 * 1024**2 - total:
            raise RuntimeError('Readback metadata byte bound')
        content = path.read_bytes()
        if len(content) != size:
            raise RuntimeError('Metadata changed during readback')
        if path.suffix == '.json':
            record = json.loads(content)
            identity = record.get('contract_id', record.get('source_contract'))
            if identity is not None and identity != CONTRACT:
                raise ValueError('Metadata contract differs')
            if path.name.endswith('.COMMITTED.json'):
                row = record['row']
                if row['source_contract'] != CONTRACT or not 2036103000 <= row['root'] <= 2036103127:
                    raise ValueError('Commit outside frozen cohort')
                relative = Path(record['archive'])
                if relative.is_absolute() or len(relative.parts) != 1 or '..' in relative.parts:
                    raise ValueError('Raw archive path outside cohort')
                archive = source / relative
                archive_metadata.append(dict(root=row['root'], archive=relative.as_posix(),
                    exists=archive.is_file(), recorded_bytes=record['bytes'],
                    actual_bytes=archive.stat().st_size if archive.is_file() else None,
                    recorded_sha256=record['sha256'], raw_content_hash_checked=False))
        (output / path.name).write_bytes(content)
        inventory.append(dict(name=path.name, bytes=len(content), sha256=hashlib.sha256(content).hexdigest()))
        total += len(content)
    result = dict(status='FRESH_VM_METADATA_READBACK_ONLY', contract_id=CONTRACT,
        observed_utc=datetime.now(timezone.utc).isoformat(), host=socket.gethostname(),
        source=str(source), elapsed_s=time.monotonic()-started, inventory=inventory,
        raw_archive_metadata=archive_metadata, original_source_writes=0,
        native_calls=0, formal_updates=0, raw_archive_audit='NOT_RUN')
    (output / 'READBACK_RECEIPT.json').write_text(json.dumps(result, indent=2), encoding='utf8')
    archive = output.with_suffix('.tar')
    with tarfile.open(archive, 'x') as packed:
        for path in sorted(output.iterdir()):
            packed.add(path, arcname=path.name)
    print(json.dumps(dict(status=result['status'], host=result['host'], files=len(inventory),
        metadata_bytes=total, archive=str(archive), archive_bytes=archive.stat().st_size,
        archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(), formal_updates=0)))


if __name__ == '__main__':
    readback()
