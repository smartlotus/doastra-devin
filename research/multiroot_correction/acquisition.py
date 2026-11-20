"""Prospective source prefixes and outcome-blind development initial states."""
from copy import deepcopy
import numpy as np
from research.skill_recovery import common,rollout as legacy_rollout
from research.privileged_native_cut import native
from research.control_induced_transfer import native_entry
from research.fte_followup.recovery_validation import physical_initial_state
from research.perception_lifecycle.probe import camera_stats
from research.synchronized_visual_capture.worker import make_backend,release
from research.terminal_development.runner import valid_initial
from research.p1_closeout.runtime import progress
from . import config,models,rollouts,selection

def initial_record(c,ledger,kind,root,backend,excluded):
    key=kind+'|'+str(root);old=common.episode_unit(ledger.run,'initials',key)
    if old:return old[0],native.from_arrays(old[1]),False
    ledger.begin_external('initials',key,dict(resets=1,rendered_pairs=1))
    obs=backend.reset(common.condition_for_cell('home'),root);backend.env.max_steps=1000
    cameras={name:camera_stats(obs[name],c['camera_health']) for name in ('cam_top','cam_side')}
    if not all(v['healthy'] for v in cameras.values()):raise ValueError('initial camera health failed')
    physical_hash,physical=physical_initial_state(backend);truth=backend.truth(obs)
    block=backend.env.model.body('T_block').id
    sampled_contact=bool(any(legacy_rollout._contact_flags(backend,block,backend.ee)))
    duplicate=physical_hash in excluded
    joint_hit=truth['dxy']<=.015 and truth['yaw_error_deg']<=5.
    eligible=(not joint_hit if kind=='source' else valid_initial(truth,sampled_contact)) and not duplicate
    reason=('known_or_repeated_initial_hash' if duplicate else 'initial_joint_success' if joint_hit
        else 'development_initial_rule_rejection' if not eligible else None)
    packet=native.capture(backend,[deepcopy(obs),deepcopy(obs)])
    row=dict(contract_digest=c['digest'],kind=kind,root_seed=root,initial_state_sha256=physical_hash,
        initial_valid=bool(eligible),rejection_reason=reason,initial_distance=float(truth['dxy']),
        initial_yaw=float(truth['yaw_error_deg']),sampled_named_body_contact=sampled_contact,
        camera_receipts=cameras)
    a=native.arrays(packet);a.update({'initial_physical__'+k:v for k,v in physical.items()})
    common.episode_unit(ledger.run,'initials',key,row=row,arrays=a);ledger.finish_external()
    return row,packet,True

def known_source_hashes(c,run):
    hashes=set(c['known_initial_hashes'])
    for roots in c['training_root_ids'].values():
        for root in roots:
            u=common.episode_unit(run,'initials','source|'+str(root))
            if u:hashes.add(u[0]['initial_state_sha256'])
    return hashes

def collect_sources(c,ledger,backend_factory=make_backend,student_factory=models.FixedStudent,release_backend=release):
    seal_path=ledger.run/'SOURCE_POOL_SEAL.json'
    if seal_path.exists():
        seal=common.read_json(seal_path)
        if seal['contract_digest']!=c['digest']:raise ValueError('foreign source seal')
        return seal
    ledger.phase('source');backend=None;student=None;rows=[]
    excluded=set(c['known_initial_hashes'])
    try:
        for source_seed,roots in c['training_root_ids'].items():
            try:
                for root in roots:
                    ledger.boundary();key=config.source_key(int(source_seed),root)
                    saved=common.episode_unit(ledger.run,'source_membership',key)
                    if saved:
                        if saved[0]['contract_digest']!=c['digest']:raise ValueError('foreign source membership')
                        rows.append(saved[0]);excluded.add(saved[0]['initial_state_sha256']);continue
                    if backend is None:
                        ledger.reserve(backends=1);backend,gpu=backend_factory()
                        common.write_json(ledger.run/'SOURCE_GPU.json',gpu)
                    initial,packet,fresh=initial_record(c,ledger,'source',root,backend,excluded)
                    excluded.add(initial['initial_state_sha256'])
                    if initial['initial_valid']:
                        source=c['initial'][source_seed]
                        def get_student():
                            nonlocal student
                            if student is None:student=student_factory(c,config.ROOT/source['run'],source['sha256'],3600,ledger)
                            return student
                        case=dict(key=key,phase='source',source_seed=int(source_seed),root_seed=root,model=f'source_{source_seed}',
                            start_step=0,limit=78,endpoint_sha256=source['sha256'],initial_state_sha256=initial['initial_state_sha256'])
                        result,a=rollouts.run(c,ledger,case,packet,backend,get_student,fresh=fresh)
                        cut=common.episode_unit(ledger.run,'cuts',key)
                        entry_available=cut is not None
                        if entry_available and not 1<=len(a['action_xy'])-72<=6:raise ValueError('missing actual source lookahead')
                        row=dict(result,key=key,source_seed=int(source_seed),root_seed=root,initial_valid=True,
                            entry_available=entry_available,entry_step=72 if entry_available else None,
                            lookahead_controls=len(a['action_xy'])-72 if entry_available else 0)
                        # Specialist native qualification consumes this prefix without re-execution.
                        common.episode_unit(ledger.run,'sources',key,row=row,arrays=a)
                    else:
                        row=dict(initial,key=key,source_seed=int(source_seed),entry_available=False,entry_step=None,
                            controls=0,lookahead_controls=0,valid=True)
                    common.episode_unit(ledger.run,'source_membership',key,row=row,arrays={});rows.append(row)
                    progress(ledger.run,'source prefixes',roots_done=len(rows),roots_planned=24,root_seed=root)
            finally:
                if student is not None:student.close();student=None
        selected=selection.source_pool(c,rows)
        seal=dict(contract_digest=c['digest'],rows=rows,selected=selected,selection_uses_future_outcomes=False)
        common.write_json(seal_path,seal);return seal
    finally:
        if student is not None:student.close()
        if backend is not None:release_backend(backend)

def development_pool(c,ledger,backend_factory=make_backend,release_backend=release):
    path=ledger.run/'DEVELOPMENT_POOL.json'
    if path.exists():
        result=common.read_json(path)
        if result['contract_digest']!=c['digest']:raise ValueError('foreign development pool')
        return result
    ledger.phase('pool');excluded=known_source_hashes(c,ledger.run);accepted=[];rejected=[];backend=None
    try:
        for root in c['development_probe_ids']:
            ledger.boundary()
            old=common.episode_unit(ledger.run,'initials','pool|'+str(root))
            if old:row=old[0]
            else:
                if backend is None:
                    ledger.reserve(backends=1);backend,_=backend_factory()
                row,_,_=initial_record(c,ledger,'pool',root,backend,excluded)
            if row['initial_state_sha256'] in excluded and row['initial_valid']:
                # On restart prior accepted rows are reconstructed in the same order.
                raise ValueError('initial pool identity collides with source/earlier pool entry')
            (accepted if row['initial_valid'] else rejected).append(row)
            excluded.add(row['initial_state_sha256'])
            progress(ledger.run,'model-blind development pool',samples_done=len(accepted),samples_planned=20,root_seed=root)
            if len(accepted)==20:break
        result=dict(contract_digest=c['digest'],status='COMPLETE' if len(accepted)==20 else 'POOL_SHORTAGE_CLOSE_VERSION',
            accepted=accepted,rejected=rejected,policy_outcomes_used_for_selection=False)
        common.write_json(path,result);return result
    finally:
        if backend is not None:release_backend(backend)
