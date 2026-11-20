"""ACT-TIME adapter to the existing Drive Store, with no local receipt substitution.

No provider client is constructed at import. Root supplies the actual original
Store and Boundary Worker after its private live exchange has completed.
"""
from pathlib import Path
import importlib.util
from research.act_time_20261021.formal_contract import digest, file_sha, read
from research.act_time_20261021.formal_ledger import durable_new
from research.act_time_20261021.formal_job import archive_evidence
from research.act_time_kaggle_20261026.prepare import inspect_run

TIER = 'PROVIDER_API_FULL_BYTE_SHA256_READBACK'
TRANSPORT_SHA = '442887732886fdaa2477aee965194407ab91d961fcb87fa8c7f4e73a9e360bb1'


def bind_original_store(transport_path, access_path, namespace_path, private_path, prefix, boundary):
    """Root-only live invocation; ShortAuth never embeds master credentials.

    `boundary` must be the original formal_access.Worker.boundary after root's
    actual private exchange. This factory neither creates nor fakes that exchange.
    """
    if file_sha(transport_path) != TRANSPORT_SHA:
        raise ValueError('Original Drive transport source differs')
    boundary('bind-existing-act-time-namespace')
    spec = importlib.util.spec_from_file_location('acttime_original_drive_transport', transport_path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    auth = module.ShortAuth(str(access_path))
    api = module.DriveAPI(auth)
    store = module.Store(api, private=Path(private_path))
    store.bind_namespace(read(namespace_path), 'act_time')
    return Publisher(store, prefix, boundary)


class Publisher:
    def __init__(self, store, prefix, boundary):
        if not prefix or not callable(boundary):
            raise ValueError('Explicit stable namespace generation and live boundary required')
        self.store, self.prefix, self.boundary = store, prefix, boundary

    def put(self, path, label):
        self.boundary('persist-' + label)
        path = Path(path)
        expected, size = file_sha(path), path.stat().st_size
        receipt = self.store.put(path, 'act_time', self.prefix + '-' + label, expected, size)
        if (receipt.get('tier') != TIER or not receipt.get('file_id')
                or receipt.get('sha256') != expected or receipt.get('bytes') != size):
            raise ValueError('Original Store did not return bound full-byte receipt')
        # Actual original DriveAPI performs GET alt=media and hashes all bytes.
        if self.store.api.verify_bytes(receipt['file_id'], expected, size) != size:
            raise ValueError('Independent provider readback length differs')
        if file_sha(path) != expected or path.stat().st_size != size:
            raise ValueError('Local evidence changed during provider transfer')
        return receipt

    def publish_open(self, path, unit):
        receipt = self.put(path, 'open-' + digest(unit['id'])[:16])
        durable_new(Path(path).parent / 'OPEN_PROVIDER.json', receipt)

    def publish_unit(self, directory, unit):
        target = Path(directory) / 'payload.tar'
        archive_evidence(directory, target)
        return self.put(target, 'unit-' + digest(unit['id'])[:16])


def continuation(folder, contract, qualification, boot_id, model_identity):
    """Check exact restored ledger and same live model; never reload or requalify."""
    result = inspect_run(folder, contract)
    if any(row['status'] == 'UNKNOWN_OPEN_NO_REPLAY' for row in result['rows']):
        raise ValueError('Unresolved formal OPEN blocks entire suffix')
    if (qualification.get('status') != 'PROSPECTIVE_QUALIFICATION_PASS'
            or qualification.get('boot_id') != boot_id
            or qualification.get('contract_identity') != digest(contract)
            or qualification.get('model_identity') != model_identity):
        raise ValueError('Current-boot qualified live model identity required; no ticket reuse')
    return result


def evaluate_existing_model(root, folder, contract_path, qualification, boot_id,
                            model, stats, model_identity, publisher):
    """Only same-boot continuation. A dead VM cannot resume with an old ticket.

    Caller keeps the one model returned by prospective qualification. Existing
    frozen evaluator handles STOP at unit boundaries and commits after readback.
    This function deliberately has no load(), qualify(), tier patch or fallback.
    """
    from research.act_time_20261021.formal_evaluate import preflight, evaluate
    from research.act_time_20261021.formal_native import Native
    contract = preflight(contract_path, root)
    continuation(folder, contract, qualification, boot_id, model_identity)
    publisher.boundary('formal-suffix')
    return evaluate(contract, folder, model, stats, model_identity,
                    lambda event: Native(Path(root) / contract['bindings']['native_package']['path'], event),
                    publisher.publish_unit, publisher.publish_open,
                    before_unit=publisher.boundary)


def verify_restored_receipt(api, path, receipt):
    """Verify downloaded restore bytes against real original provider object."""
    path = Path(path)
    if (receipt.get('tier') != TIER or not receipt.get('file_id')
            or file_sha(path) != receipt.get('sha256') or path.stat().st_size != receipt.get('bytes')):
        raise ValueError('Restore receipt/local bytes differ')
    if api.verify_bytes(receipt['file_id'], receipt['sha256'], receipt['bytes']) != receipt['bytes']:
        raise ValueError('Restore provider bytes differ')
    return True
