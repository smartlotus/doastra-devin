"""Adapt ACT-TIME bindings to the existing exact final-capsule TAR reader."""
from research.mx_formal_archive_20261024.final_archive import validate_provider, restore_checkpoint, bound_asset, read


def source(contract, *, expected_checkpoint=None):
    b = contract['bindings']
    def ref(name):
        value = b[name]
        if value.get('status') != 'BOUND':
            raise ValueError('Actual bound ACT-TIME model metadata required: '+name)
        return {key:value[key] for key in ('path','bytes','sha256')}
    if (contract.get('seed') != 7101 or contract.get('dose') != 96
            or contract.get('final_step') != 5000 or contract.get('optimizer_updates') != 0):
        raise ValueError('Original final96 inference-only scope required')
    checkpoint=ref('checkpoint') if expected_checkpoint is None else expected_checkpoint
    return dict(manifest=ref('model_manifest'), provider=ref('model_provider_ref'),
                receipt=ref('final_receipt'), checkpoint=checkpoint,
                checkpoint_identity=contract['model_identity'])


def download_source(root, contract):
    """Derive expected bytes from verified metadata without claiming local presence."""
    if contract['bindings']['checkpoint'].get('status')!='UNBOUND':
        raise ValueError('Fresh unbound checkpoint required before restoration')
    metadata=contract['bindings']['model_manifest']
    if metadata.get('status')!='BOUND':raise ValueError('Bound original manifest required')
    model=read(bound_asset(root,metadata))
    expected=dict(path='inputs/model/checkpoint.pt',bytes=model['checkpoint_bytes'],
                  sha256=model['checkpoint_sha256'])
    result=source(contract,expected_checkpoint=expected)
    validate_provider(root,result)
    return result


def restore_missing(root, contract, get, work):
    """Restore a missing capsule; caller binds it only after byte verification."""
    expected=download_source(root,contract)
    _,provider,_=validate_provider(root,expected)
    receipt=restore_checkpoint(root,expected,provider,get,work)
    return expected['checkpoint'],receipt


def validate(root, contract):
    return validate_provider(root, source(contract))


def restore(root, contract, provider, get, work):
    # The shared reader checks full TAR SHA, exactly four regular members,
    # original final receipt/RUN/TERMINAL bytes and identity before installing.
    # get remains the caller's bounded, credential-aware provider transport.
    return restore_checkpoint(root, source(contract), provider, get, work)
