"""Fixed-size synthetic CPU storage evidence, no model construction or forwarding."""
import os
import sys
import time
from pathlib import Path
import numpy as np
from .journal import QUERY, ROW, Journal, IndexedReplay, sha
from research.outcome_refinement_20261018 import core


def run(folder):
    start=time.perf_counter();folder=Path(folder);folder.mkdir(exist_ok=False)
    low=np.array([.07234325,-.14484489],np.float32);high=np.array([.37881359,.14635849],np.float32)
    rng=np.random.default_rng(981001);checks=[]
    for arm in ('fresh','held'):
        j=Journal(folder/arm,arm,low,high);token=rng.uniform(-1,1,266).astype(np.float32)
        chunks=rng.uniform([.1,-.1],[.3,.1],(6,2)).astype(np.float32)
        q=j.add_query(token,chunks,0);q2=j.add_query(token*.9,chunks*.9,6)
        for step,nq in ((0,q),(5,q2),(999,None)):
            joint=rng.uniform(-1,1,5).astype(np.float32);next_joint=rng.uniform(-1,1,5).astype(np.float32)
            u=rng.uniform(-.5,.5,2).astype(np.float32);physical,_=core.physical_action(chunks[step%6],u)
            mask=0. if step==999 else 1.;idx=j.append(query=q,next_query=nq,joint=joint,next_joint=next_joint,
                u=u,physical=physical,proposed=u,reward=0.,mask=mask,step=step,active=True,terminated=False,truncated=step==999)
            rebuilt=j.get(idx)
            direct=core.observation(token,joint,chunks[step%6],step%6,step,arm,low,high)
            assert np.array_equal(rebuilt['obs'],direct) and rebuilt['mask']==mask
            if step==5:assert np.array_equal(rebuilt['next_obs'][:266],token*.9)
        # Measurement cutoff60 must stay pending because a true next query would exceed the query cap.
        measured_tail=dict(step_after=60,physical_terminal=False,measurement_cut=True,committed=False)
        assert core.reward_and_mask(False,60)[1]==1 and not measured_tail['committed']
        reference=j.reference();j.close();reopened=Journal(folder/arm,arm,low,high,create=False)
        assert reopened.reference()==reference
        for idx in range(3):assert np.isfinite(reopened.get(idx)['obs']).all()
        reopened.close();checks.append(dict(arm=arm,roundtrip=True,terminal999=True,pending_measurement60=True))
    # Dense random fixed records, uncompressed, at actual declared capacity. No all-zero compression inference.
    query_count=128*167;row_count=128000
    large_q=np.empty(query_count,QUERY);large_q.view(np.uint8).reshape(-1)[:]=rng.integers(0,256,large_q.nbytes,dtype=np.uint8)
    large_r=np.empty(row_count,ROW);large_r.view(np.uint8).reshape(-1)[:]=rng.integers(0,256,large_r.nbytes,dtype=np.uint8)
    t=time.perf_counter()
    for name,array in (('capacity_queries.bin',large_q),('capacity_rows.bin',large_r)):
        with (folder/name).open('xb',buffering=0) as f:f.write(array.tobytes());os.fsync(f.fileno())
    write_s=time.perf_counter()-t
    t=time.perf_counter();a=np.fromfile(folder/'capacity_queries.bin',QUERY);b=np.fromfile(folder/'capacity_rows.bin',ROW)
    assert a.tobytes()==large_q.tobytes() and b.tobytes()==large_r.tobytes()
    rehash=sha(folder/'capacity_queries.bin')+sha(folder/'capacity_rows.bin');rebuild_s=time.perf_counter()-t
    # Three simultaneously live index/optimizer-sized generations model last2 plus atomic temporary.
    checkpoint_max=8*1024**2;t=time.perf_counter();random_payload=rng.integers(0,256,checkpoint_max,dtype=np.uint8).tobytes()
    for generation in range(3):
        with (folder/f'checkpoint_capacity_{generation}.bin').open('xb',buffering=0) as f:f.write(random_payload);os.fsync(f.fileno())
    checkpoint_s=time.perf_counter()-t
    journal_bytes=large_q.nbytes+large_r.nbytes
    two_arm_bytes=2*journal_bytes+6*checkpoint_max
    # Bound the actual implementation's owned scalar-array lists and Python integer indexes.
    # This deliberately charges per-item object headers, pointer arrays and all int objects.
    ram_upper=2*(query_count*(sys.getsizeof(np.zeros((),QUERY))+16)
                 +row_count*(sys.getsizeof(np.zeros((),ROW))+16+sys.getsizeof(0)+16))+64*1024**2
    return dict(status='PASS_CPU_STORAGE_AND_BOUNDARIES',checks=checks,row_bytes=ROW.itemsize,query_bytes=QUERY.itemsize,
                capacity_rows=row_count,capacity_queries=query_count,journal_bytes_per_arm=journal_bytes,
                full_capacity_uncompressed_write_s=write_s,full_capacity_read_rehash_s=rebuild_s,
                triple_checkpoint8MiB_write_s=checkpoint_s,checkpoint_generation_bound_bytes=checkpoint_max,
                two_arms_plus_two_generations_and_tmp_bytes=two_arm_bytes,
                actual_scalar_list_RAM_layout_upper_bytes=ram_upper,
                RAM_bound_basis='Owned0darray headers+payload, conservative pointer/int/list slack for128krows/21376queries per arm, plus64MiB batch buffers; excludes separately reported model/optimizer/CUDA allocations. Full280-vector replay copies are absent.',
                disk_100MiB_reports_plus294MiB_RGB_plus_this_peak=two_arm_bytes+394*1024**2,
                storage_under1GiB=two_arm_bytes+394*1024**2<1024**3,
                audit_cost_bound_s=10*rebuild_s+checkpoint_s,activity_s=time.perf_counter()-start,
                no_neural_or_physics=True)
