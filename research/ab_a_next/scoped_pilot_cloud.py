"""Bound and normalize one prospectively frozen A2 scientific shard."""

from qualification_process import read, require
import scoped_throughput_cloud as common


FAMILY = 'ab_a_next_a2_scoped_pilot_20261116'
REF_PREFIX = 'lotus30/doastra-ab-a-a2-scoped-pilot-20261116-s'
ACTIVE_SECONDS = 1500
FINALIZATION_SECONDS = 120
LEASE_SECONDS = 1740


def operation_limits(roots):
    totals = dict(controls=0, physics_steps=0, resets=0, renders=0, restores=0, active_queries=0,
                  shadow_queries=0, optimizer_updates=0, capture_controls=0, branch_controls=0, initial_controls=0)
    for row in roots:
        cut = row['cut_control']
        parents = len(row['head_order'])
        branches = parents*len(row['branch_order'])
        totals['resets'] += parents
        totals['restores'] += branches
        totals['capture_controls'] += cut*parents
        totals['branch_controls'] += (1000-cut)*branches
        totals['active_queries'] += (len(range(0,cut,6))+1)*parents + len(range(cut+6,1000,6))*branches
    totals['controls'] = totals['capture_controls']+totals['branch_controls']
    totals['physics_steps'] = 50*totals['controls']
    totals['renders'] = totals['controls']+totals['resets']+totals['restores']
    return totals


def validate(spec):
    number = spec['shard']
    plan = spec['scientific_plan']
    roots = plan['roots'][(number-1)*4:number*4]
    require(common.binding(plan) == plan['binding'] and spec['binding'] == common.binding(spec)
        and type(number) is int and 1 <= number <= 8 and spec['run_id'] == f'{FAMILY}_s{number:02d}'
        and spec['roots'] == roots and len(roots)==4 and spec['mode']=='SCOPED_A2_PILOT'
        and spec['scope_id']=='AB11.12-A2-SCOPED-001' and plan['root_count']==32
        and plan['per_shard_active_seconds_cap']==spec['active_seconds']==ACTIVE_SECONDS
        and plan['per_shard_finalization_seconds_cap']==spec['finalization_seconds']==FINALIZATION_SECONDS
        and spec['limits']==operation_limits(roots) and spec['evidence_cap_bytes']==common.EVIDENCE_CAP
        and spec['process_member_cap']==384 and spec['formal_A2_execution_enabled'] is True
        and spec['automatic_replay'] is False, 'Frozen prospective scientific shard differs')
    require(all(root['candidate_order'] < 32 and set(root['head_order'])=={6101,6102}
        and set(root['branch_order'])=={'COMPLETE_OLD_TAIL','COMPLETE_NEW_PREFIX','NEW_FIRST_ACTION_ONLY'}
        and root['cut_control']==root['nominal_time_epoch']+root['old_age'] for root in roots),
        'Exact head, treatment and cut schedules required')


def verify_roots(spec):
    qualification=qualify_existing_journals(spec)
    roots=[]
    for row in spec['roots']:
        verified=common.verify_root(dict(spec,engineering_root=dict(id=row['root_id'],order=row['candidate_order'],
            reset_seed=row['reset_seed'],native_vector_sha256=row['native_vector_sha256'])))
        roots.append(dict(candidate=verified['engineering_root'],archive=verified['archive'],precheck=verified['precheck']))
    return dict(roots=roots,outcome_free_source=True,engineering_roots_excluded=[318,319],
                accepted_engineering_journals=qualification)


def qualify_existing_journals(spec):
    """Exercise the new verifier on an already closed full native timeout in cloud."""
    from pathlib import Path
    import json
    import tarfile
    from a02_cloud_native import exact_file
    from scoped_pilot_audit import verify_archive

    pin=spec['engineering_qualification']['archive']
    source=exact_file(Path('/kaggle/input'),pin['name'],pin['sha256'])
    require(source.stat().st_size==pin['bytes'],'Closed engineering archive size differs')
    with tarfile.open(source,'r:gz') as archive:
        def load(name):
            with archive.extractfile(name) as stream:
                return json.load(stream)
        previous=load('INPUTS.json'); result=load('THROUGHPUT_RESULT.json')
        process=load('PROCESS_MANIFEST.json')
        require(previous['run_id']=='ab_a_next_a2_scoped_throughput_20261116_004'
            and result['status']=='FULL_TASK_TIMING_COMPUTED' and previous['cut_control']==1
            and previous['engineering_root']['order']==318,'Closed engineering disposition differs')
        row=dict(root_id=previous['engineering_root']['id'],reset_seed=previous['engineering_root']['reset_seed'],
            native_vector_sha256=previous['engineering_root']['native_vector_sha256'],cut_control=1,
            head_order=previous['head_order'])
        wrapped=dict(result,roots=[dict(root_id=row['root_id'],heads=result['heads'])])
        bound=dict(previous,roots=[row])
        with archive.extractfile('PROCESS.tar.gz') as stream:
            verified=verify_archive(stream,process['files'],bound,wrapped,strip_prefix=row['root_id']+'/',
                                    legacy_engineering=True)
    require(len(verified['branch_outcomes'])==6 and any(r['status']=='TIMEOUT' for r in verified['branch_outcomes']),
            'Existing native success and full-horizon timeout must both qualify')
    return verified


def normalize(spec, roots):
    planned={r['root_id']:r for r in spec['roots']}
    cut_rows, branch_rows = [], []
    seen = set()
    for root in roots:
        require(root['root_id'] in planned and root['root_id'] not in seen, 'Unexpected or duplicate result root')
        expected=planned[root['root_id']]
        require(root['order']==expected['order'] and root['split']==expected['split']
                and root['cut_control']==expected['cut_control'], 'Native root assignment differs')
        seen.add(root['root_id'])
        heads=set()
        for head in root['heads']:
            h=head['head']
            require(h in expected['head_order'] and h not in heads, 'Unexpected duplicate native head')
            heads.add(h)
            status={'ELIGIBLE':'ELIGIBLE','INVALID_INITIAL':'INVALID_INITIAL',
                'CAPTURE_ORIGINAL_NATIVE_FULL_SUCCESS':'PARENT_SUCCESS',
                'CAPTURE_SELECTED_ACTION_OUTSIDE_ENVELOPE':'PARENT_ENVELOPE_REFUSAL'}.get(head['cut_status'],'UNKNOWN')
            cut_rows.append(dict(root_id=root['root_id'],head=h,status=status))
            arms=set()
            for branch in head['branches']:
                arm=branch['arm']
                require(status=='ELIGIBLE' and arm in expected['branch_order'] and arm not in arms
                    and branch['committed_controls'] <= 1000-expected['cut_control'], 'Native branch identity differs')
                arms.add(arm)
                known=branch['status'] in ('SUCCESS','TIMEOUT','ENVELOPE_REFUSAL')
                if branch['status']=='TIMEOUT':
                    require(branch['next_absolute_control']==1000, 'Premature timeout label')
                branch_rows.append(dict(root_id=root['root_id'],head=h,arm=arm,
                                        status=branch['status'] if known else 'UNKNOWN'))
            require(status=='ELIGIBLE' or not arms, 'Unavailable parent has branch outcome')
    return dict(cut_rows=cut_rows, branch_rows=branch_rows)


def finalize(spec, process, worker, result, compute):
    result.update(engineering_only=False,formal_A2_execution_enabled=True)
    compute.update(engineering_only=False,formal_A2_execution_enabled=True)
    roots=worker['payload']['roots'] if worker else [read(p) for p in sorted(process.glob('*/ROOT_RESULT.json'))]
    normalized=normalize(spec,roots)
    wanted={(r['root_id'],h) for r in spec['roots'] for h in r['head_order']}
    cuts={(r['root_id'],r['head']):r['status'] for r in normalized['cut_rows']}
    branches={(r['root_id'],r['head'],r['arm']):r['status'] for r in normalized['branch_rows']}
    branch_keys={(root,head,arm) for root,head in wanted if cuts.get((root,head))=='ELIGIBLE'
        for arm in next(r['branch_order'] for r in spec['roots'] if r['root_id']==root)}
    complete=(worker is not None and result['failure'] is None and result['budget']['pending'] is None
              and cuts.keys()==wanted and all(s!='UNKNOWN' for s in cuts.values())
              and branches.keys()==branch_keys and all(s!='UNKNOWN' for s in branches.values()))
    result.update(status='SCOPED_SCIENTIFIC_SHARD_COMPUTED' if complete else 'SCOPED_SCIENTIFIC_SHARD_PARTIAL',
        roots=roots,normalized=normalized,engineering_only=False,formal_A2_execution_enabled=True,
        planned_shard=spec['shard'],scientific_plan_binding=spec['scientific_plan']['binding'])
    compute.update(status='GPU_SCIENTIFIC_COMPUTED_DURABLE_UPLOAD_PENDING' if complete else 'PARTIAL_OR_FAILED_DURABLE_UPLOAD_PENDING',
        completed_sources=[spec['run_id']] if complete else [], engineering_only=False,
        new_Y_labels=sum(row['status'] in ('SUCCESS','TIMEOUT','ENVELOPE_REFUSAL') for row in normalized['branch_rows']),
        formal_A2_execution_enabled=True)
    if complete:
        from scoped_pilot_audit import verify_directory
        result['native_journal_audit'] = verify_directory(process,spec,result)


def cloud_job(spec,work,source):
    return common.cloud_job(spec,work,source,validator=validate,worker_module='scoped_pilot_worker',
                            root_verifier=verify_roots,result_transform=finalize)
