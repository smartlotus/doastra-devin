"""One-writer resumable GETs from the exact ACT terminal inventory."""
import hashlib
import importlib.util
from pathlib import Path, PurePosixPath
import time

from common import OUTPUTS, ROOT, lock, observer, output, prepared, proof, put, read, reference, transaction

TERMINAL = {'COMPLETE', 'ERROR', 'CANCELLED'}
RESERVED = {'receipts', 'interrupted', 'root_collection.json', 'root_collection.json.part',
            'provider.log', 'source_inventory.json', 'source_inventory.json.part', '.collection.lock'}


class IncompleteMember(RuntimeError):
    """The original receiver retained an incomplete body for inspection."""


def load_receiver():
    path = ROOT / 'reports/three_lines_completion_20261031/smolvla/recovery031/fast_collection/collect031.py'
    spec = importlib.util.spec_from_file_location('act_exact_response_receiver', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def inventory_path(revision):
    return observer(revision) / 'private/DOWNLOAD_INVENTORY.private.json'


def validate_inventory(revision, inventory, receiver):
    identity = inventory['identity']
    saved = read(transaction(revision) / 'SAVE_RESPONSE.json')
    assert identity['ref'] == reference(revision) == saved['ref'].removeprefix('/code/')
    assert identity['kernel_id'] == saved['kernelId']
    assert identity['version'] == saved['versionNumber'] == 1 and identity['provider_status'] in TERMINAL
    assert identity['source_binding'] == 'ALL_JSON_FIELDS_EQUAL_AFTER_SOURCE_ARRAY_JOIN'
    assert identity['frozen_notebook'] == proof(prepared(revision) / 'kernel/notebook.ipynb')
    assert len(identity['source_sha256']) == 64
    entries = inventory['entries']
    assert entries
    receiver.check_names(e['name'] for e in entries)
    assert not {PurePosixPath(e['name']).parts[0].casefold() for e in entries} & RESERVED
    return identity, entries


def preserve_interrupted(path, root, member, reason):
    assert path.is_file() and path.resolve().is_relative_to(root)
    folder = root / 'interrupted' / str(time.time_ns())
    assert folder.resolve().is_relative_to(root)
    folder.mkdir(parents=True)
    expected = proof(path)
    kept = folder / 'original.bin'
    put(folder / 'INTENT.json', dict(member=member, previous_path=str(path),
                                     reason=reason, original=expected))
    path.rename(kept)
    assert proof(kept) == expected
    put(folder / 'PRESERVED.json', dict(original=expected, provider_mutations=0))


def collect(revision):
    import requests

    receiver = load_receiver()
    inventory = read(inventory_path(revision))
    identity, entries = validate_inventory(revision, inventory, receiver)
    root = output(revision).resolve()
    assert root.parent == OUTPUTS.resolve()
    root.mkdir(exist_ok=True)
    deadline = time.monotonic() + 900
    with lock(root / '.collection.lock'), requests.Session() as session:
        session.headers.update({'Accept-Encoding': 'identity', 'Connection': 'close'})
        binding = root / 'SOURCE_INVENTORY.json'
        invariant = dict(identity={key: value for key, value in identity.items() if key != 'observed_epoch'},
                         names=sorted(entry['name'] for entry in entries))
        if binding.exists():
            assert read(binding) == invariant, 'Refreshed inventory differs from original immutable output'
        else:
            pending = binding.with_name(binding.name + '.part')
            if pending.exists():
                preserve_interrupted(pending, root, binding.name, 'interrupted source inventory publication')
            receiver.write_json(binding, invariant)
        receipts = root / 'receipts'
        receipts.mkdir(exist_ok=True)
        files = {}
        for entry in entries:
            assert time.monotonic() < deadline, 'ACT collection deadline'
            name = entry['name']
            target = root / name
            assert target.resolve().is_relative_to(root)
            receipt = receipts / (hashlib.sha256(name.encode()).hexdigest() + '.json')
            if receipt.exists():
                old = read(receipt)
                assert old['member'] == name and old['actual'] == proof(target)
                files[name] = old['actual']
                continue
            for path, reason in ((target.with_name(target.name + '.part'), 'short or interrupted response'),
                                 (target, 'original without completion receipt'),
                                 (receipt.with_name(receipt.name + '.part'), 'interrupted receipt publication')):
                if path.exists():
                    preserve_interrupted(path, root, name, reason)
            with session.get(entry['url'], stream=True, timeout=(15, 90)) as response:
                try:
                    actual = receiver.receive(response, target, deadline=deadline)
                except AssertionError as exc:
                    if str(exc) != 'Partial provider body retained without completion receipt':
                        raise
                    raise IncompleteMember(name) from exc
            receiver.write_json(receipt, dict(member=name, actual=actual))
            files[name] = actual
        log = root / 'PROVIDER.log'
        if not log.exists():
            log.write_text(inventory['log'], encoding='utf8')
        terminal = root / 'ROOT_COLLECTION.json'
        result = dict(identity, status='EXACT_TERMINAL_OUTPUT_COLLECTED', files=files, inventory_complete=True,
                      output_file_count=len(files), scientific_completion_claimed=False, observed_epoch=time.time())
        if terminal.exists():
            prior = read(terminal)
            assert all(prior[k] == v for k, v in result.items() if k != 'observed_epoch')
        else:
            pending = terminal.with_name(terminal.name + '.part')
            if pending.exists():
                preserve_interrupted(pending, root, terminal.name, 'interrupted terminal collection receipt')
            receiver.write_json(terminal, result)
        return result
