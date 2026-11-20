"""Actual exporter and portable readers in an isolated NumPy-only child."""
from pathlib import Path
import argparse,json,os,sys
SOURCE=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(SOURCE))
from research.pusht_dataset192_cloud_20261022.common import read,write,sha,copy_evidence,disk

def execute(base):
    import numpy as np
    if sys.platform!='linux' or sys.version_info[:2]!=(3,13) or np.__version__!='2.2.6':raise ValueError('Frozen LinuxCP313/NumPy2.2.6 required')
    base=Path(base);inputs=base/'packet/inputs';config=read(inputs/'EXPORT_CONFIG.json');admission=read(inputs/'source_data/ADMISSION_INPUTS.json')
    if config['max_export_array_bytes']!=32*1024**3 or config['disk_floor_bytes']!=8*1024**3:raise ValueError('Original array/disk limits required')
    from research.pusht_dataset192_20261022.export import export_pool
    from research.pusht_dataset192_20261022.package import finalize
    from research.pusht_act_pool_20261021.portable_unit.manifest import verify
    from research.pusht_act_pool_20261021.portable_unit.dataset_adapter import validate_selection,check_stats,Dataset
    from research.pusht_act_pool_20261021.portable_unit.pool_provenance import validate_pool_sources
    disk(base);portable=base/'portable_export';portable.mkdir()
    write(base/'STATE.json',dict(stage='EXPORT_ACTUAL96_ARRAYS',native=0,model=0,training=0))
    export_pool(config,admission['records'],admission['audits'],read(base/'RAW_DOWNLOADED.json'),portable/'data',float('inf'))
    copy_evidence(inputs/'source_data',portable/'data')
    receipt=finalize(portable,read(inputs/'EXPERIMENT.json'),admission['collection_contract_id'])
    # Relocate actual data, not a mocked manifest or import-only probe.
    relocated=base/'portable_independent_root'
    if relocated.exists():raise FileExistsError('Independent root already exists')
    os.rename(portable,relocated)
    m=verify(relocated);validate_selection(m,relocated);check_stats(relocated,m);validate_pool_sources(relocated,m)
    dataset=Dataset(relocated,m,m['data']['large_episode_ids'])
    for index,row in enumerate(dataset.rows):
        batch=dataset.batch_numpy([(index,0),(index,row['steps']-1)])
        if batch['action'].shape!=(2,16,2) or batch['action_is_pad'].shape!=(2,16) or batch['action_is_pad'][1].sum()!=15:
            raise ValueError('Actual relocated portable reader action/mask differs')
        if not all(np.isfinite(value).all() for value in batch.values()):raise ValueError('Nonfinite relocated reader batch')
    if any(name in sys.modules for name in ('torch','mujoco','tensorflow')):raise RuntimeError('CPU export imported an unneeded model/native stack')
    proof=dict(status='REAL_EXPORTED_DATA_RELOCATED_READER_STATS_SOURCE_PASS',receipt=receipt,
               portable_root=str(relocated),manifest_sha256=sha(relocated/'manifest.json'),numpy=np.__version__,
               relocated_reader_episodes=len(dataset.rows),first_and_last_anchors_checked=192,
               actual_native_calls=0,actual_model_calls=0,actual_training_updates=0)
    write(base/'COMPUTE_RESULT.json',proof);return proof

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',required=True);a=p.parse_args();execute(a.base)
