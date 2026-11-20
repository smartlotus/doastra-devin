"""Disk safety at existing work-unit boundaries; no observer or background writer."""
import shutil
from pathlib import Path
from research.skill_recovery import common

class StorageLow(RuntimeError):pass

def check(run,c,*,usage=shutil.disk_usage):
    if 'storage' not in c:return
    run=Path(run);s=c['storage'];target=run
    while not target.exists():target=target.parent
    free=usage(target).free
    needed=s['free_floor_bytes']+s['safe_unit_write_bytes']
    if free<needed:
        report=dict(status='STORAGE_SAFETY_STOP',contract_digest=c['digest'],free_bytes=free,required_free_bytes=needed,
            reserve_for_complete_unit=s['safe_unit_write_bytes'],reason='Do not begin another action/forward/trial; preserve all committed evidence.')
        common.write_json(run/'STORAGE_SAFETY.json',report)
        raise StorageLow(f'Disk safety: free {free} < required {needed}; no new work')

def estimate(c):
    """Conservative planning assumptions; the runtime guard covers larger future data."""
    s=c['storage'];calls=13760;frame=2*224*224*3;pair=2*frame;truth=1192
    full=s['planning_full_native_bytes'];delta=s['planning_delta_bytes']
    rows=[
        ('query_RGB_history_and_arrays',calls*(pair+8192),'13760 histories; all RGB uncompressed plus8KiB/query'),
        ('END_RGB_native_delta_trace',calls*(pair+delta+16384),'13760 ENDs; raw RGB,128KiB planned delta,16KiB trace/metadata'),
        ('one_native_anchor',c['storage']['anchor_length']+4096,'one complete raw bound anchor; no rotation'),
        ('initial_packets',64*(pair+full+8192),'64 resets;8MiB planned full native plus raw two-frame cameras'),
        ('source_cuts',24*(pair+full+8192),'all24 fixed72cuts retained, not only12selected'),
        ('expert_synchronized_chunks',((2880+2*600)*frame)+600*16384,'2880 controls; <=600chunks using <=10primitives/root and H6'),
        ('corrective_fragments',2904*frame+2880*truth+12*8192,'12possible240-action fragments, both histories, traces duplicated'),
        ('expert_checkpoint_two_slots',24*(pair+full+241*truth+8192),'two persistent slots per12cases, not all revisions'),
        ('expert_trials_and_sweeps',240072*(truth+24)+5772*12288+120*48*429*8,'all reserved trial paths, initial states, receipts and all fixed sweep proposals'),
        ('training_checkpoints',32*s['planning_checkpoint_bytes'],'4heads*8persistent milestone checkpoints;8MiB each, no pruning'),
        ('merged_rollouts_and_sources',(82392+1872)*truth+13760*128,'full rollouts plus duplicate source records and predictions'),
        ('features_pool_and_units',2820*4096+2820*1168,'all legal windows, feature receipts and final aggregate'),
        ('JSON_indices_allocation_and_logs',60000*4096+32*1024*1024,'60000small metadata/allocation slots plus32MiB logs'),
        ('safe_unit_atomic_write_reserve',s['safe_unit_write_bytes'],'256MiB covers up to64MiB native/delta/anchor and final expert RGB fragment/checkpoint writes'),
        ('minimum_free_floor',s['free_floor_bytes'],'512MiB residual floor retained after protected unit writes')]
    return dict(estimated_required_free_bytes=sum(v for _,v,_ in rows),categories=[dict(category=n,bytes=v,assumption=a) for n,v,a in rows],
        guarantee='Planning estimate only. Native compression, delta size, repeated manual pauses, model/checkpoint growth and external disk writers can exceed assumptions. The safe-unit guard may pause before full matrix; resource interruption is not policy failure.',
        assumptions=dict(planned_delta_bytes=delta,planned_full_native_bytes=full,uncompressed_RGB=True,initial_qualification='Known9files contain8distinct native payloads; future states unobserved.'))

def preflight(root,c,*,usage=shutil.disk_usage):
    free=usage(root).free;needed=c['storage_planning']['estimated_required_free_bytes']
    if free<needed:raise StorageLow(f'Whole-run storage planning estimate {needed} exceeds current free {free}; do not launch')
    return dict(free_bytes=free,estimated_required_free_bytes=needed,assumptions_are_not_guarantee=True)
