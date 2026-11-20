"""Restore original DATA192 shards and final model before formal36 preflight."""
from pathlib import Path
import shutil
from research.act_time_20261021.formal_contract import read,file_sha,validate
from research.act_time_20261021.formal_data_transport import restore as restore_dataset,implementation
from research.pusht_formal_eval_20261024.ledger import durable_new
from .model_archive import download_source
from .restore_assets import restore as restore_assets

DATA_BYTES=2723082240
DATA_SHA='b14f6875a5e195cdf6546db0f694883d021f6fa6bf1f65ec55a8d96c2ed6d5cd'


def restore(root,contract_path,provider_ref,api_factory,boundary,get,stop):
    root=Path(root).resolve();contract_path=Path(contract_path).resolve()
    contract_path.relative_to(root);contract=read(contract_path)
    if set(validate(contract,root,require_bound=False))!={'checkpoint','selection'}:
        raise ValueError('Exact metadata-bound formal36 contract required')
    expected=download_source(root,contract)
    artifact=provider_ref.get('artifact',{})
    if (artifact.get('bytes')!=DATA_BYTES or artifact.get('sha256')!=DATA_SHA
            or len(provider_ref.get('parts',[]))!=41):
        raise ValueError('Original DATA192 archive and 41 ordered parts required')
    implementation().validate(provider_ref)
    if shutil.disk_usage(root).free<2*DATA_BYTES+2*expected['checkpoint']['bytes']+1024**3:
        raise ValueError('Insufficient cloud scratch space for original archives')
    stop();work=root/'cold_assets';work.mkdir(exist_ok=False)
    durable_new(work/'INTENT.json',dict(contract_sha256=file_sha(contract_path),
        dataset_artifact=artifact,model_checkpoint=expected['checkpoint'],optimizer_updates=0))
    archive=work/'DATA192.tar'
    try:
        proof=restore_dataset(provider_ref,api_factory,boundary,archive)
        if (proof.get('status')!='INDEPENDENT_ALL_PARTS_AND_ARCHIVE_FULL_SHA256_PASS'
                or proof.get('bytes')!=DATA_BYTES or proof.get('sha256')!=DATA_SHA
                or proof.get('parts')!=41):
            raise ValueError('Actual ordered full-TAR readback required')
        durable_new(work/'DATA_RESTORE.json',proof);stop()
        result=restore_assets(root,contract_path,archive,artifact,get,stop)
        durable_new(work/'ASSETS_READY.json',result)
        return result
    except BaseException as error:
        durable_new(work/'FAILURE.json',dict(error_type=type(error).__name__,automatic_replay=False))
        raise
