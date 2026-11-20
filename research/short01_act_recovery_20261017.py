"""One explicit parent-checkpoint lineage; preserve failed original evidence."""
from pathlib import Path
import argparse
import copy
import json
import os
import sys
import time
import traceback

ENTRY = time.monotonic()
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from research import short01_act_formal_20261017 as f

PARENT = f.RUN
RUN = ROOT/'runs/short01_act_recovery_20261017'
PLAN = ROOT/'plans/20261017_short01_act_recovery'
CHECKPOINT = PARENT/'7101/recovery_002000_03.pt'
ORIGINAL = dict(train_seed=f.train_seed, update=f.model.update,
                draw=f.model.Sampler.draw, commit=f.Budget.commit,
                admission=f.admit_command, storage=f.require_storage)
SEMANTIC = ('stochastic_cvae_loss', 'padding_masked_l1_native_mean', 'mean_kld',
            'valid_action_vectors', 'drawn_windows', 'gradient_norm', 'group_lrs')
ACTIVE = {}


def resolved_sources(contract):
    sources=dict(contract['source_manifest'])
    for path in sorted((PLAN/'source_revisions').glob('*.json')):
        revision=f.read(path)
        if revision['contract_digest']!=contract['contract_sha256']:
            raise ValueError('Recovery source revision contract differs')
        for name,change in revision['changes'].items():
            if sources[name]!=change['old']:raise ValueError('Recovery source revision parent differs')
            sources[name]=change['new']
    return sources


def verify_revised_sources(mapping):
    contract=ACTIVE['contract'];accepted=f.read(PLAN/'LOCAL_ACCEPTANCE.json')
    sources=resolved_sources(contract)
    revisions={p.name:f.data.sha(p) for p in sorted((PLAN/'source_revisions').glob('*.json'))}
    if accepted['resolved_source_digest']!=f.digest(sources) or accepted['source_revision_files']!=revisions:
        raise ValueError('Recovery source acceptance drift')
    f.smoke.verify_sources(sources)


def failure_allocator_stats():
    import torch
    try:
        values=torch.cuda.memory_stats()
        keys=('allocated_bytes.all.current','reserved_bytes.all.current','inactive_split_bytes.all.current','num_alloc_retries','num_ooms')
        return {k:values.get(k,'UNKNOWN') for k in keys}
    except BaseException as error:
        return dict(status='UNKNOWN',error=type(error).__name__)


def prefix_elapsed():
    b=ACTIVE['budget']
    old=ACTIVE['parent_spent']
    return (sum(b.state['spent_s'][k]-old[k] for k in ('preparation','train7101'))
            + max(0.,time.monotonic()-b.anchor))


def telemetry():
    """Best effort only; failed telemetry must never replace the primary error."""
    import psutil
    import torch
    out = dict(utc=f.common.now_utc(), pid=os.getpid())
    for key, call in dict(allocated=torch.cuda.memory_allocated,
                          reserved=torch.cuda.memory_reserved,
                          peak_allocated=torch.cuda.max_memory_allocated,
                          peak_reserved=torch.cuda.max_memory_reserved,
                          device_free_total=torch.cuda.mem_get_info,
                          process_rss=lambda: psutil.Process().memory_info().rss,
                          system_available=lambda: psutil.virtual_memory().available).items():
        try:
            out[key] = call()
        except BaseException as error:
            out[key] = dict(status='UNKNOWN', error=type(error).__name__)
    return out


def comparison(actual, expected):
    return [key for key in SEMANTIC if actual.get(key) != expected.get(key)]


def combined_storage(roots, output_cap, free_floor, reserved_temp_peak, **kwargs):
    all_roots = list(dict.fromkeys([PARENT, *map(Path, roots)]))
    return ORIGINAL['storage'](all_roots, output_cap, free_floor, reserved_temp_peak, **kwargs)


def prepare():
    import torch
    if (PLAN/'CONTRACT.json').exists() or (RUN/'BUDGET.json').exists():
        raise FileExistsError('Existing recovery package: do not recreate it')
    if f.common.owner_alive(PARENT) or (PARENT/'owner.json').exists():
        raise ValueError('Original owner has not closed')
    parent_contract = f.read(f.PLAN/'CONTRACT.json')
    parent_budget = f.read(PARENT/'BUDGET.json')
    if parent_budget['status'] != 'INCOMPLETE' or parent_budget['completed_steps'] != {'7101': 2141, '7102': 0}:
        raise ValueError('Unexpected original stop point')
    if parent_budget['pending']['key'] != '7101|update2142':
        raise ValueError('Unknown original reservation differs')
    receipt = f.read(CHECKPOINT.with_suffix('.json'))
    if f.data.sha(CHECKPOINT) != receipt['sha256']:
        raise ValueError('Original checkpoint changed')
    payload = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    if f.smoke.recursive_hash(payload) != receipt['state_identity'] or payload['step'] != 2000:
        raise ValueError('Original complete payload identity differs')
    manifest = f.read(f.REPORT/'ACT_DATA_MANIFEST.json')
    sampler = f.model.Sampler([r['steps'] for r in manifest['rows'] if r['split']=='train'], 17101)
    sampler.restore(payload['sampler'])
    expected = {}
    for step in range(2001, 2146):
        expected[str(step)] = [sampler.draw(4) for _ in range(4)]
    PLAN.mkdir(parents=True, exist_ok=True)
    f.atomic(PLAN/'EXPECTED_SAMPLING.json', dict(steps=expected,
             interpretation='Reconstructed from saved2000 sampler plus unchanged code; original per-step IDs were not saved'))
    paths = dict(parent_contract['source_manifest'])
    old_dispatcher = ROOT/'reports/fte_paper_act_baseline_20261017/FORMAL_FROZEN_DISPATCHER.ps1'
    dispatcher_key = str(ROOT/'scripts/run.ps1')
    if f.data.sha(old_dispatcher) != paths[dispatcher_key]:
        raise ValueError('Original dispatcher archive differs')
    f.verify_sources({p:h for p,h in paths.items() if p != dispatcher_key})
    paths[dispatcher_key] = f.data.sha(ROOT/'scripts/run.ps1')
    for p in (Path(__file__), CHECKPOINT, CHECKPOINT.with_suffix('.json'),
              PARENT/'BUDGET.json', PARENT/'INCOMPLETE.json', PARENT/'7101/TRAINING.jsonl',
              PARENT/'7101/INITIALIZATION.json', PLAN/'EXPECTED_SAMPLING.json',
              PLAN/'SCIENTIFIC_DECISION.md', PLAN/'PREEXECUTION_ACTIVITY.json'):
        paths[str(p)] = f.data.sha(p)
    contract = copy.deepcopy(parent_contract)
    contract.pop('contract_sha256')
    contract.update(schema='short01-ACT-single-technical-lineage-v1', source_manifest=paths,
                    parent_contract_digest=parent_contract['contract_sha256'], parent_run=str(PARENT),
                    parent_checkpoint_sha256=receipt['sha256'], parent_pending_unknown=parent_budget['pending'],
                    replay_qualification=dict(first_step=2001,last_step=2145,max_wall_s=180,
                         semantic_fields=list(SEMANTIC), compare_old_steps=[2001,2141],
                         missing_original_sampling_ids=True, compare_wall_or_memory=False,
                         unknown2142_is_not_a_match=True, no_retry=True),
                    storage_includes_original_formal_run=True)
    contract['counter_caps'].update(updates=10142, sampled_windows=162272)
    contract['contract_sha256'] = f.digest(contract)
    f.atomic(PLAN/'CONTRACT.json', contract)
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN/'7101').mkdir(exist_ok=True)
    # Copying numerical states is explicit migration, never modification of parent.
    original_training_identity = copy.deepcopy(payload['training_identity'])
    payload['parent_contract_digest'] = payload['contract_digest']
    payload['contract_digest'] = contract['contract_sha256']
    target = RUN/'7101/recovery_002000_03.pt'
    combined_storage([RUN], contract['persistent_bytes'], contract['free_floor_bytes'],
                     contract['serialized_checkpoint_reservation_bytes'])
    with target.open('xb') as stream:
        torch.save(payload, stream); stream.flush(); os.fsync(stream.fileno())
    check = torch.load(target, map_location='cpu', weights_only=False)
    if f.smoke.recursive_hash(check) != f.smoke.recursive_hash(payload) or check['training_identity'] != original_training_identity:
        raise ValueError('Migration readback/state mismatch')
    f.atomic(target.with_suffix('.json'), dict(step=2000, sha256=f.data.sha(target),
             state_identity=f.smoke.recursive_hash(check), contract_digest=contract['contract_sha256'], bytes=target.stat().st_size))
    (RUN/'7101/INITIALIZATION.json').write_bytes((PARENT/'7101/INITIALIZATION.json').read_bytes())
    migrated = copy.deepcopy(parent_budget)
    migrated.update(contract_digest=contract['contract_sha256'], pending=None, session_open=None,
                    completed_steps={'7101':2000,'7102':0}, status='PREPARED_MIGRATED',
                    parent_unknown_preserved=parent_budget['pending'], logical_restart_step=2000)
    preparation_activity = time.monotonic()-ENTRY + f.read(PLAN/'PREEXECUTION_ACTIVITY.json')['measured_cpu_tests_s']
    migrated['spent_s']['preparation'] += preparation_activity
    if migrated['spent_s']['preparation'] >= contract['stage_caps_s']['preparation']:
        raise f.Incomplete('Preparation cap after charged migration')
    f.atomic(RUN/'BUDGET.json', migrated)
    f.atomic(RUN/'MIGRATION_RECEIPT.json', dict(parent_checkpoint=str(CHECKPOINT),
             parent_sha256=receipt['sha256'], migrated_sha256=f.data.sha(target),
             numerical_training_identity_unchanged=original_training_identity,
             parent_failed_unknown_preserved=True, extra_preparation_charged_s=preparation_activity,
             parent_validation_windows_reused=4035, logical_step=2000,
             no_extra145_updates=True, no_formal_test_opened=True))
    print(json.dumps(dict(status='PREPARED_SINGLE_LINEAGE', contract_digest=contract['contract_sha256'])))


def tracked_draw(self, count):
    result = ORIGINAL['draw'](self, count)
    if 'draws' in ACTIVE:
        ACTIVE['draws'].append([list(v) for v in result])
    return result


def instrumented_update(policy, optimizer, scheduler, dataset, sampler, guard=lambda:None):
    logical_step = int(scheduler.last_epoch)+1
    ACTIVE.update(draws=[], context=(policy,optimizer,scheduler,sampler))
    is_prefix = ACTIVE['seed']==7101 and logical_step <= 2145
    if is_prefix and prefix_elapsed() >= 180:
        raise f.Incomplete('Single qualification prefix180s exhausted')
    before = telemetry()
    try:
        result = ORIGINAL['update'](policy,optimizer,scheduler,dataset,sampler,guard=guard)
    except BaseException as error:
        f.atomic(RUN/'FAILURE_DETAIL.json', dict(error_type=type(error).__name__,error=str(error),
                 traceback=traceback.format_exc(), before=before, after=telemetry(),
                 allocator_stats=failure_allocator_stats(),drawn_microbatch_index=len(ACTIVE.get('draws',[])),
                 seed=ACTIVE['seed'], logical_step=logical_step, no_automatic_retry=True))
        raise
    mismatch=[]
    if is_prefix:
        expected=ACTIVE['sampling'][str(logical_step)]
        if ACTIVE['draws'] != expected:
            mismatch.append('reconstructed_sampler_order')
        if logical_step <= 2141:
            mismatch.extend(comparison(result,ACTIVE['old_rows'][logical_step]))
    f.append(RUN/f"{ACTIVE['seed']}/MEMORY.jsonl", dict(step=logical_step,
             before=before,after=telemetry(),sample_order_digest=f.digest(ACTIVE['draws']),
             replay_metric_mismatch=mismatch,old_comparison_available=logical_step<=2141 and ACTIVE['seed']==7101))
    if mismatch:
        raise f.Incomplete('Replay evidence differs: '+repr(mismatch))
    if is_prefix and prefix_elapsed() >= 180:
        raise f.Incomplete('Single qualification prefix180s exhausted')
    return result


def checkpoint_after_prefix(budget):
    ORIGINAL['commit'](budget)
    if ACTIVE.get('seed')==7101 and budget.state['completed_steps']['7101']==2145 and not (RUN/'QUALIFICATION.json').exists():
        p,o,lr,s=ACTIVE['context']
        receipt=f.save_state(RUN/'7101',2145,p,o,lr,s,ACTIVE['contract'],budget,[0,1000,2000])
        elapsed=prefix_elapsed()
        if elapsed >= 180:
            raise f.Incomplete('Qualification checkpoint/readback exceeded180s')
        f.atomic(RUN/'QUALIFICATION.json',dict(status='PASS_FINITE_REPLAY_PREFIX',
                 steps=[2001,2145],old_semantic_rows_exactly_equal=141,
                 original_per_step_sampling_ids='NOT_SAVED; new draws match saved-sampler reconstruction',
                 original_stepwise_weight_hashes='NOT_SAVED; no bitwise state claim at2141',
                 restored_full_state_matches=True,checkpoint2145=receipt,elapsed_including_load_s=elapsed,
                 OOM_root_cause='UNRESOLVED; this prefix does not reproduce the original error'))
        budget.tick(force=True)


def recovered_train_seed(seed, contract, budget, resume=False):
    ACTIVE['seed']=seed
    ACTIVE['budget']=budget
    result=ORIGINAL['train_seed'](seed,contract,budget,resume=resume or seed==7101)
    ACTIVE.pop('context',None)
    return result


def admit(resume, contract):
    if f.read(RUN/'BUDGET.json')['status'] == 'PREPARED_MIGRATED' and not resume:
        if f.common.owner_alive(RUN) or (RUN/'STOP').exists() or (ROOT/'STOP').exists():
            raise ValueError('Existing owner/STOP')
        state=f.read(RUN/'BUDGET.json')
        if state['pending'] or state['session_open'] or state['completed_steps']!={'7101':2000,'7102':0}:
            raise ValueError('Invalid migrated starting cursor')
        return
    ORIGINAL['admission'](resume,contract)


def execute(resume=False):
    f.RUN=RUN;f.PLAN=PLAN
    ACTIVE['contract']=f.read(PLAN/'CONTRACT.json')
    ACTIVE['parent_spent']=f.read(PARENT/'BUDGET.json')['spent_s']
    ACTIVE['sampling']=f.read(PLAN/'EXPECTED_SAMPLING.json')['steps']
    ACTIVE['old_rows']={r['step']:r for r in (json.loads(v) for v in (PARENT/'7101/TRAINING.jsonl').read_text(encoding='utf8').splitlines())}
    f.model.Sampler.draw=tracked_draw;f.model.update=instrumented_update
    f.train_seed=recovered_train_seed;f.Budget.commit=checkpoint_after_prefix
    f.admit_command=admit;f.require_storage=combined_storage;f.verify_sources=verify_revised_sources
    try:
        f.run(resume=resume)
    except BaseException as error:
        if not (RUN/'FAILURE_DETAIL.json').exists():
            f.atomic(RUN/'FAILURE_DETAIL.json',dict(error_type=type(error).__name__,error=str(error),
                     traceback=traceback.format_exc(),telemetry=telemetry(),no_automatic_retry=True))
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','run','resume','status','monitor','pause'])
    args=parser.parse_args()
    if args.command=='prepare':prepare()
    elif args.command in ('run','resume'):execute(resume=args.command=='resume')
    else:
        f.RUN=RUN;f.PLAN=PLAN
        if args.command=='pause':f.atomic(RUN/'STOP',dict(source='explicit operator pause',utc=f.common.now_utc()))
        else:f.status(watch=args.command=='monitor')
