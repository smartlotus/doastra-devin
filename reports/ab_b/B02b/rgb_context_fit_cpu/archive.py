"""Bind the existing archive operator to one completed ref outside its old prefix."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import entry

ROOT, WORK, base = entry.ROOT, entry.WORK, entry.base


def require(condition, message):
    if not condition:
        raise ValueError(message)


def operator():
    entry.configure()
    frozen = entry.load()
    binding = base.transport.checked_relay(ROOT, frozen, WORK)
    original = base.transport.relay_module(ROOT)
    source_path = Path(original.__file__)
    raw = source_path.read_bytes()
    require(base.proof(source_path) == binding['shared_sources']['drive_relay.py'], 'original bound operator changed')
    old = 're.fullmatch(r"lotus30/doastra-ab-b-[a-z0-9-]+", args.ref)'
    new = ('(args.ref == "lotus30/doastra-b-rgb-context-fit-20261115-001" '
           'and args.kernel_id == 145157970 and args.version == 1)')
    text = raw.decode('utf-8')
    require(text.count(old) == 1, 'original prefix check is not the reviewed expression')
    revised = text.replace(old, new)
    compile(revised, 'rgb-context-ref-bound-archive-operator', 'exec')
    module = ModuleType('rgb_context_ref_bound_archive')
    module.__file__ = str(source_path)
    exec(compile(revised, 'rgb-context-ref-bound-archive-operator', 'exec'), module.__dict__)
    require(Path(module.worker.__file__).read_bytes() == Path(original.worker.__file__).read_bytes(),
            'cloud transfer worker changed')
    return frozen, binding, original, module, raw, revised.encode('utf-8')


def revision():
    frozen, binding, original, module, raw, revised = operator()
    ref, kernel, notebook = base.transport.saved_shard(frozen, 1, WORK / 'shard_01')
    require((ref, kernel) == (entry.REF, 145157970), 'repair is restricted to the exact original Save')
    compact_path = WORK / 'prediction_readback/AB_B_B02A_RESULT.json'
    compact = base.read(compact_path)
    require(compact['contract_id'] == frozen['contract_id'] and compact['status'] == 'COMPLETE',
            'completed scientific evidence differs')
    original.result_archive(compact, f"ab-b-b02a-{frozen['contract_id'][:12]}-s01", frozen['contract_id'], 1)
    value = dict(contract_id=frozen['contract_id'], exact_compute=dict(ref=ref, kernel_id=kernel, version=1),
                 notebook_sha256=notebook, original_private_binding=base.proof(WORK / 'PRIVATE_RELAY_BINDING.json'),
                 original_operator=dict(bytes=len(raw), sha256=sha256(raw).hexdigest()),
                 ref_bound_operator=dict(bytes=len(revised), sha256=sha256(revised).hexdigest()),
                 revision_program=base.proof(Path(__file__)), compact=base.proof(compact_path),
                 original_archive=compact['archive'],
                 failure='Old host operator requires the literal doastra-ab-b prefix; completed ref uses doastra-b.',
                 change='Replace that one prefix predicate with equality to the exact ref, numeric kernel145157970 and version1. '
                        'All source/version/privacy, manifest, reserved-object, private-folder, cloud full-byte and metadata checks remain.',
                 scientific_replay=False, shared_sources_modified=False, cloud_worker_modified=False,
                 original_transfer_intent_created_before_repair=False)
    path = WORK / 'DELIVERY_REVISION_001.json'
    if path.exists():
        require(base.read(path) == value, 'stored exact-ref delivery revision differs')
    else:
        base.write(path, value)
    return frozen, binding, module


def main(operation):
    frozen, binding, relay = revision()
    if operation == 'qualify':
        return dict(status='EXACT_REF_ARCHIVE_REVISION_QUALIFIED', contract_id=frozen['contract_id'],
                    compute=dict(ref=entry.REF, kernel_id=145157970, version=1),
                    original_manifest_validated=True, scientific_replay=False)
    target = WORK / 'shard_01'
    ref, kernel, notebook = base.transport.saved_shard(frozen, 1, target)
    args = SimpleNamespace(ref=ref, kernel_id=kernel, version=1, run_folder=target,
            run_id=f"ab-b-b02a-{frozen['contract_id'][:12]}-s01", notebook_sha256=notebook,
            folder_id=binding['folder_id'], folder_name=binding['folder_name'], ancestor=binding['ancestor'],
            ancestor_branch=binding['ancestor_branch'], hosted_admission=True, contract_id=frozen['contract_id'], shard=1)
    with relay.writer(WORK / 'control_shard_01'), relay.writer(target / 'drive_relay'):
        return relay.dispatch(ROOT, target, args)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('qualify', 'dispatch'))
    try:
        print(json.dumps(main(parser.parse_args().operation), indent=2))
    except Exception as error:
        print(json.dumps(dict(error_type=type(error).__name__, safe_detail=str(error)
                             if isinstance(error, ValueError) or type(error).__name__ == 'RelayError' else None)))
        raise SystemExit(1)
