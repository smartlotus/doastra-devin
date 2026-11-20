"""Per-case evidence seal for the existing MX010 suffix publisher.

Only the admitted single worker may call this. No provider implementation,
credentials, scheduler, replay, or fabricated historical journal lives here.
"""
import hashlib
import json
import os
from pathlib import Path
import tarfile


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_once(path, value):
    with Path(path).open('x', encoding='utf8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())


def receipt(publish, path, label):
    digest = sha(path)
    result = publish(path, label)
    if (not isinstance(result, dict)
            or result.get('tier') != 'PROVIDER_API_FULL_BYTE_SHA256_READBACK'
            or not isinstance(result.get('file_id'), str) or not result['file_id'].strip()
            or type(result.get('bytes')) is not int or result['bytes'] != Path(path).stat().st_size
            or result.get('sha256') != digest or sha(path) != digest):
        raise ValueError('Exact full-byte provider readback required')
    return result


class CasePersistence:
    """Drop-in publish callback; returns only after result AND capsule readback.

    Capsules contain all public evaluation files at this closed case boundary,
    including the fresh native ledger and its derived historical baseline. They
    exclude the separate capsule directory and credential trees. Failure leaves
    OPENED/partial archive and never retries automatically.
    """
    def __init__(self, evaluation, proposal, publish, storage):
        self.evaluation = Path(evaluation).resolve()
        self.proposal = proposal
        self.publish = publish
        self.storage = storage
        self.folder = self.evaluation.parent / 'suffix_case_capsules'
        self.folder.mkdir(exist_ok=False)
        self.index = 0

    def __call__(self, path, label):
        path = Path(path).resolve()
        if path.parent != self.evaluation:
            raise ValueError('Only this evaluation publisher is supported')
        if not label.endswith('-RESULT'):
            return receipt(self.publish, path, label)
        if self.index >= len(self.proposal['units']):
            raise ValueError('Suffix publication exceeds fixed units')
        unit = self.proposal['units'][self.index]
        if label != unit + '-RESULT' or path.name != unit + '.RESULT.json':
            raise ValueError('Out-of-order or historical result publication')
        row = json.loads(path.read_bytes())
        trajectory = self.evaluation / (unit + '.npz')
        if row['unit']['id'] != unit or row['trajectory_sha256'] != sha(trajectory):
            raise ValueError('Case trajectory binding differs')
        ledger = self.evaluation / 'native_ledger'
        baseline = json.loads((ledger / 'INHERITED_DERIVED_BASELINE.json').read_bytes())
        if (baseline['proposal'] != self.proposal
                or baseline['original009_ledger_restored'] is not False):
            raise ValueError('Fresh suffix baseline/proposal required')
        required = [ledger / name for name in ('IDENTITY.json', 'NATIVE_BUDGET.json')]
        required += [self.evaluation / (unit + '.OPENED.json'), self.evaluation.parent / 'IDENTITY.json']
        if not all(p.is_file() for p in required):
            raise ValueError('Current raw ledger, OPENED and run identity required')
        generation = self.folder / ('case_' + str(self.index).zfill(2))
        generation.mkdir(exist_ok=False)
        write_once(generation / 'OPENED.json', {'unit': unit, 'automatic_replay': False})
        files = []
        for source in sorted(self.evaluation.rglob('*')):
            if source.is_symlink() or source.name == 'private':
                raise ValueError('Private/symlink evidence refused')
            if source.is_file():
                files.append((source, 'evaluation/' + source.relative_to(self.evaluation).as_posix()))
        for name in ('IDENTITY.json', 'STOP'):
            source = self.evaluation.parent / name
            if source.exists():
                if source.is_symlink():
                    raise ValueError('Symlink run identity/control refused')
                files.append((source, name))
        inventory = {name: {'sha256': sha(p), 'bytes': p.stat().st_size} for p, name in files}
        # Existing storage guard owns capacity. Reserve full uncompressed archive
        # plus tar overhead before writing; no prior generation is removed.
        self.storage(sum(x['bytes'] + 2048 for x in inventory.values()) + 10240)
        write_once(generation / 'MANIFEST.json', {'unit': unit, 'files': inventory,
                   'original009_ledger_restored': False, 'scope': 'NEW_SUFFIX_EVIDENCE_WITH_DERIVED_BASELINE'})
        archive = generation / 'EVIDENCE.tar'
        with tarfile.open(archive, 'x') as target:
            target.add(generation / 'MANIFEST.json', arcname='MANIFEST.json', recursive=False)
            for source, name in files:
                target.add(source, arcname=name, recursive=False)
        with archive.open('r+b') as durable:
            os.fsync(durable.fileno())
        with tarfile.open(archive, 'r') as saved:
            if set(saved.getnames()) != set(inventory) | {'MANIFEST.json'}:
                raise ValueError('Capsule member inventory differs')
            for source, name in files:
                member = saved.extractfile(name)
                h = hashlib.sha256()
                for chunk in iter(lambda: member.read(1024 * 1024), b''):
                    h.update(chunk)
                if h.hexdigest() != inventory[name]['sha256'] or sha(source) != inventory[name]['sha256']:
                    raise ValueError('Evidence changed while sealing')
        result_ref = receipt(self.publish, path, label)
        capsule_ref = receipt(self.publish, archive, unit + '-EVIDENCE-CAPSULE')
        write_once(generation / 'COMMITTED.json', {'unit': unit, 'result': result_ref,
                   'capsule': capsule_ref, 'archive_sha256': sha(archive), 'members': len(files) + 1})
        self.index += 1
        return result_ref


def execute(source_root, assessment, proposal, root, contract, directory,
            training, publish, storage, *, boundary):
    """Same signature as original suffix entry; existing supervisor owns STOP.

    STOP does not interrupt persistence: already produced evidence must be saved.
    Original runner observes STOP before the next case/renewal boundary.
    """
    from research.mx_kaggle_20261026.private_exchange001.launch010_suffix001.runtime import execute as original
    publisher = CasePersistence(directory, proposal, publish, storage)
    return original(source_root, assessment, proposal, root, contract, directory,
                    training, publisher, storage, boundary=boundary)
