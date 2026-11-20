"""Collect an exact publication pair despite unrelated runtime-file pagination."""
from hashlib import sha256
import inspect
import json
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import entry

ROOT, WORK, base = entry.ROOT, entry.WORK, entry.base
EXACT = ('lotus30/doastra-ab-b-recovery-rgb-cpu-20261115-001', 145166819, 1)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def publication_pair(args, files):
    """Only the exact two root paths are publication inputs, not the venv tree."""
    require((args.ref, args.kernel_id, args.version) == EXACT, 'pagination revision is exact-version scoped')
    require({'AB_B_B02A_RESULT.json', 'AB_B_B02A_NATIVE.tar'} <= files.keys(), 'root publication pair missing')
    return True


def operator():
    entry.configure()
    frozen, _ = entry.load()
    binding = base.transport.checked_relay(ROOT, frozen, WORK)
    original = base.transport.relay_module(ROOT)
    source = Path(original.__file__)
    require(base.proof(source) == binding['shared_sources']['drive_relay.py'], 'bound original operator changed')
    compact_path = WORK/'compact_readback/AB_B_B02A_RESULT.json'
    direct = base.read(WORK/'compact_readback/RECEIPT.json')
    pin = base.proof(compact_path)
    require(direct['status'] == 'EXACT_VERSION_COMPACT_READ' and direct['kernel_id'] == EXACT[1]
            and direct['version'] == EXACT[2] and direct['compact'] == pin
            and not direct['raw_archive_downloaded'], 'numeric-version compact read witness differs')
    compact = base.read(compact_path)
    original.result_archive(compact, f"ab-b-b02a-{frozen['contract_id'][:12]}-s01", frozen['contract_id'], 1)
    raw = source.read_bytes()
    text = raw.decode('utf-8')
    old = 'not listing.next_page_token and len(files) == len(entries)'
    new = '_publication_pair_is_bound(args, files) and len(files) == len(entries)'
    require(text.count(old) == 1, 'original pagination expression changed')
    revised = text.replace(old, new)
    old = '    archive = result_archive(json.loads(body), args.run_id, getattr(args, "contract_id", None),'
    new = ('    require(proof(body) == _expected_compact_pin, "Numeric-version compact body differs")\n'+old)
    require(revised.count(old) == 1, 'original compact archive binding changed')
    revised = revised.replace(old, new)
    module = ModuleType('recovery_publication_pair_archive')
    module.__file__ = str(source)
    module.__dict__.update(_publication_pair_is_bound=publication_pair, _expected_compact_pin=pin)
    exec(compile(revised, 'recovery-exact-pair-archive', 'exec'), module.__dict__)
    require(Path(module.worker.__file__).read_bytes() == Path(original.worker.__file__).read_bytes(), 'cloud transfer worker changed')
    value = dict(contract_id=frozen['contract_id'], exact_compute=dict(ref=EXACT[0], kernel_id=EXACT[1], version=EXACT[2]),
        original_operator=dict(bytes=len(raw), sha256=sha256(raw).hexdigest()),
        revised_operator=dict(bytes=len(revised.encode()), sha256=sha256(revised.encode()).hexdigest()),
        helper_sha256=sha256(inspect.getsource(publication_pair).encode()).hexdigest(),
        revision_program=base.proof(Path(__file__)), direct_compact=pin,
        direct_compact_witness=base.proof(WORK/'compact_readback/RECEIPT.json'),
        archive=compact['archive'],
        failure='Original100-entry listing has a next page because disposable runtime files were saved.',
        change='Select only the two exact root publication paths from their observed first page; require exactref/id/version, '
               'unique observed full paths and byte equality to the separately downloaded numeric-version compact. '
               'Do not claim a complete listing of unrelated venv files. Retain all saved-source/privacy/terminal/member, '
               'archivefullbyte/privatefolder/reservedobject/cloudreadback/independentmetadata checks.',
        scientific_replay=False, shared_sources_modified=False, cloud_worker_modified=False)
    return frozen, binding, module, value


def main(operation):
    frozen, binding, relay, value = operator()
    path = WORK/'DELIVERY_REVISION_001.json'
    if path.exists():
        require(base.read(path) == value, 'stored publication-pair delivery revision differs')
    else:
        base.write(path, value)
    if operation == 'qualify':
        return dict(status='EXACT_PUBLICATION_PAIR_QUALIFIED', compute=value['exact_compute'],
                    archive=value['archive'], scientific_replay=False)
    target = WORK/'shard_01'
    ref, kernel, notebook = base.transport.saved_shard(frozen, 1, target)
    require((ref, kernel, 1) == EXACT, 'original Save differs')
    args = SimpleNamespace(ref=ref, kernel_id=kernel, version=1, run_folder=target,
        run_id=f"ab-b-b02a-{frozen['contract_id'][:12]}-s01", notebook_sha256=notebook,
        folder_id=binding['folder_id'], folder_name=binding['folder_name'], ancestor=binding['ancestor'],
        ancestor_branch=binding['ancestor_branch'], hosted_admission=True, contract_id=frozen['contract_id'], shard=1)
    with relay.writer(WORK/'control_shard_01'), relay.writer(target/'drive_relay'):
        return relay.dispatch(ROOT, target, args)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('qualify', 'dispatch'))
    try:
        print(json.dumps(main(parser.parse_args().operation), indent=2))
    except Exception as error:
        print(json.dumps(dict(error_type=type(error).__name__, safe_detail=str(error) if isinstance(error, ValueError) else None)))
        raise SystemExit(1)
