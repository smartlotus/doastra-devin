"""Fixed ACT two-seed training; retained tests are a separate, sealed stage."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import sys
import time

ENTRY = time.monotonic()
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from research import short01_act_data_20261017 as data
from research import short01_act_model_20261017 as model
from research import short01_act_smoke_20261017 as smoke
from research.readout_recovery_controls_20261017 import atomic, verify_sources, require_storage, Incomplete
from research.skill_recovery import common

PLAN = ROOT / 'plans/20261017_short01_act_formal'
RUN = ROOT / 'runs/short01_act_formal_20261017'
REPORT = ROOT / 'reports/fte_paper_act_baseline_20261017'
SEEDS = (7101, 7102)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def append(path, value):
    with Path(path).open('a', encoding='utf8') as f:
        f.write(json.dumps(value, allow_nan=False) + '\n')
        f.flush()
        os.fsync(f.fileno())


def prepare():
    """CPU/source-only freeze; no model, physics, rendering or new root."""
    if (PLAN / 'CONTRACT.json').exists():
        raise FileExistsError('Preserve the existing formal contract')
    audit = read(REPORT / 'ACT_SMOKE_AUDIT.json')
    if audit['status'] != 'PASS_SAVED_ENGINEERING_AUDIT':
        raise ValueError('Complete engineering acceptance missing')
    prior = read(smoke.PLAN / 'CONTRACT.json')
    sources = smoke.resolved_sources(prior)
    # The old engineering dispatcher is a historical asset. The formal run
    # binds the new dispatcher independently; no old contract is rewritten.
    verify_sources({p: h for p, h in sources.items() if Path(p) != ROOT / 'scripts/run.ps1'})
    paths = set(sources) | {str(Path(__file__).resolve()), str(ROOT / 'scripts/run.ps1')}
    paths |= {str(ROOT / p) for p in common.runtime_source_identity()}
    paths |= {str(PLAN / 'SCIENTIFIC_DECISION.md'), str(REPORT / 'ACT_SMOKE_AUDIT.json'),
              str(PLAN / 'PREEXECUTION_ACTIVITY.json'), str(ROOT / 'operations/short01_act/entry.ps1')}
    c = dict(schema='short01-ACT-formal-v1', authority='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016; human short01; Astra complete finite decision',
             source_manifest={p: data.sha(p) for p in sorted(paths)}, seeds=list(SEEDS),
             updates_each=5000, effective_batch=16, microbatch=4, accumulate=4,
             sampler_seeds={str(s): s + 10000 for s in SEEDS},
             optimizer=dict(name='AdamW', policy_lr=1e-4, backbone_lr=1e-5, weight_decay=1e-4, clip=10.),
             scheduler=dict(warmup=500, cosine_endpoint=5000), precision='float32',
             validation_steps=[0, 1000, 2000, 3000, 4000, 5000], validation_windows_each=1345,
             final_train_diagnostic_windows=5746, diagnostic_windows_total=27632,
             checkpoints=dict(every_updates=500, every_activity_s=600, keep_recovery_generations=2, final_separate=True),
             stage_caps_s=dict(preparation=1800, train7101=12000, train7102=12000, evaluation=7200),
             total_activity_cap_s=33000, persistent_bytes=8 * 1024**3, free_floor_bytes=2 * 1024**3,
             serialized_checkpoint_reservation_bytes=800 * 1024**2,
             no_test_before_both_final_hashes=True, no_smoke_weights=True,
             counter_caps=dict(updates=10000, sampled_windows=160000, diagnostic_windows=27632,
                               serving_queries=444, attempts=200, actions=200000, queries=33400,
                               physics=10000000, renders=400800),
             retained_id_manifest=str(REPORT / 'FTE_DATA_AND_RETAINED_IDS.json'),
             evaluation='separate frozen evaluator after both final endpoints; no replacement/retry; new six-contrast Holm family',
             profile='two fresh processes per seed; first+10warmup+100timed queries each; no physics; preparation cap',
             pause='STOP deferred to next complete update or complete diagnostic boundary; save full state; clean explicit resume only',
             interruption='uncommitted update/diagnostic is UNKNOWN, retained charge, no automatic replay',
             l1_paused=True, external_submission_authorized=False)
    c['contract_sha256'] = digest(c)
    PLAN.mkdir(parents=True, exist_ok=True)
    atomic(PLAN / 'CONTRACT.json', c)
    atomic(PLAN / 'PREPARATION_ACTIVITY.json', dict(measured_prepare_s=time.monotonic()-ENTRY,
           prior_actual_cpu_tests_s=read(PLAN / 'PREEXECUTION_ACTIVITY.json')['measured_cpu_tests_s']))
    print(json.dumps(dict(status='FORMAL_TRAINING_PREPARED', contract_digest=c['contract_sha256'])))


class Budget:
    def __init__(self, contract, stage):
        self.c = contract
        self.path = RUN / 'BUDGET.json'
        self.anchor = ENTRY
        self.last_persist = ENTRY
        if self.path.exists():
            self.state = read(self.path)
            if self.state['contract_digest'] != contract['contract_sha256']:
                raise ValueError('Budget contract mismatch')
            if self.state['session_open'] or self.state['pending']:
                raise Incomplete('Prior unclosed work is UNKNOWN; no replay or refund')
        else:
            self.state = dict(contract_digest=contract['contract_sha256'], spent_s={k: 0. for k in contract['stage_caps_s']},
                              actual={k: 0 for k in contract['counter_caps']}, pending=None, session_open=None,
                              completed_steps={str(s): 0 for s in SEEDS}, status='PREPARED')
            activity_path = PLAN / 'PREPARATION_ACTIVITY.json'
            if activity_path.exists():
                activity = read(activity_path)
                self.state['spent_s']['preparation'] += activity['measured_prepare_s'] + activity['prior_actual_cpu_tests_s']
        self.stage = stage
        self.state['session_open'] = dict(pid=os.getpid(), stage=stage)
        self.state['status'] = 'RUNNING'
        self.tick(force=True)

    def tick(self, force=False):
        now = time.monotonic()
        self.state['spent_s'][self.stage] += max(0., now - self.anchor)
        self.anchor = now
        if force or now - self.last_persist >= 2:
            require_storage([RUN], self.c['persistent_bytes'], self.c['free_floor_bytes'], 0)
            atomic(self.path, self.state)
            atomic(RUN / 'STATUS.json', dict(status=self.state['status'], stage=self.stage,
                   completed_steps=self.state['completed_steps'], contract_digest=self.c['contract_sha256'],
                   spent_s=self.state['spent_s'], observed_utc=common.now_utc()))
            self.last_persist = now
        self.check_caps()
        if shutil.disk_usage(ROOT).free < self.c['free_floor_bytes']:
            raise Incomplete('Free disk floor')

    def check_caps(self):
        if any(self.state['spent_s'][k] >= cap for k, cap in self.c['stage_caps_s'].items()) or sum(self.state['spent_s'].values()) >= self.c['total_activity_cap_s']:
            raise Incomplete('Stage/aggregate activity cap; no borrowing')

    def reserve(self, key, counts):
        self.tick()
        if self.state['pending']:
            raise Incomplete('Uncommitted prior unit')
        for k, n in counts.items():
            if n < 0 or self.state['actual'][k] + n > self.c['counter_caps'][k]:
                raise Incomplete('Counter cap: ' + k)
        for k, n in counts.items():
            self.state['actual'][k] += n
        self.state['pending'] = dict(key=key, reserved=counts, status='UNKNOWN_UNTIL_COMMIT')
        self.tick(force=True)

    def commit(self):
        self.state['pending'] = None
        self.tick(force=True)

    def close(self, status):
        # Even a failed or over-budget invocation retains its elapsed cost.
        self.state['spent_s'][self.stage] += max(0., time.monotonic() - self.anchor)
        self.anchor = time.monotonic()
        if status.startswith('TRAINING_COMPLETE'):
            try:
                self.check_caps()
            except Incomplete:
                self.state['status'] = 'INCOMPLETE'
                self.state['session_open'] = None
                atomic(self.path, self.state)
                raise
        self.state['session_open'] = None
        self.state['status'] = status
        atomic(self.path, self.state)
        atomic(RUN / 'STATUS.json', dict(status=status, stage=self.stage,
               completed_steps=self.state['completed_steps'], contract_digest=self.c['contract_sha256'],
               spent_s=self.state['spent_s'], observed_utc=common.now_utc()))


def stop_requested():
    return (ROOT / 'STOP').exists() or (RUN / 'STOP').exists()


def save_state(folder, step, policy, optimizer, scheduler, sampler, contract, budget, validation_steps, final=False):
    import torch
    require_storage([RUN], contract['persistent_bytes'], contract['free_floor_bytes'],
                    contract['serialized_checkpoint_reservation_bytes'])
    target = folder / ('final.pt' if final else f'recovery_{step:06d}_{len(validation_steps):02d}.pt')
    if target.exists():
        receipt = read(target.with_suffix('.json'))
        if receipt['sha256'] != data.sha(target) or receipt['step'] != step:
            raise ValueError('Existing checkpoint mismatch')
        return receipt
    training_identity = smoke.state_identity(policy, optimizer, scheduler, sampler)
    payload = dict(step=step, contract_digest=contract['contract_sha256'], model=policy.state_dict(),
                   optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), sampler=sampler.state(),
                   rng=model.rng_state(), training_identity=training_identity,
                   validation_steps=list(validation_steps), budget_actual=dict(budget.state['actual']))
    tmp = target.with_suffix('.pt.tmp')
    with tmp.open('xb') as f:
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())
    check = torch.load(tmp, map_location='cpu', weights_only=False)
    identity = smoke.recursive_hash(payload)
    if identity != smoke.recursive_hash(check):
        raise ValueError('Checkpoint readback mismatch')
    del check
    os.replace(tmp, target)
    receipt = dict(step=step, sha256=data.sha(target), state_identity=identity,
                   contract_digest=contract['contract_sha256'], bytes=target.stat().st_size)
    atomic(target.with_suffix('.json'), receipt)
    # Only explicitly recyclable generations of this new run are removed.
    if not final:
        old = sorted(folder.glob('recovery_*.pt'))[:-2]
        for p in old:
            if p.parent.resolve() != folder.resolve() or not p.name.startswith('recovery_'):
                raise ValueError('Checkpoint cleanup scope')
            p.unlink()
            p.with_suffix('.json').unlink()
    budget.tick()
    return receipt


def diagnostics(policy, dataset, label, step, folder, budget):
    n = sum(r['steps'] for r in dataset.rows)
    budget.reserve(f'{label}|{step}', dict(diagnostic_windows=n))
    result = model.validation(policy, dataset, guard=budget.tick)
    if result['windows'] != n:
        raise ValueError('Incomplete diagnostic split')
    atomic(folder / f'{label}_{step:06d}.json', result)
    budget.commit()
    return result


def train_seed(seed, contract, budget, resume=False):
    import torch
    folder = RUN / str(seed)
    folder.mkdir(exist_ok=True)
    if (folder / 'RESULT.json').exists():
        result = read(folder / 'RESULT.json')
        if result['final_sha256'] != data.sha(folder / 'final.pt'):
            raise ValueError('Completed endpoint changed')
        return result
    manifest = read(REPORT / 'ACT_DATA_MANIFEST.json')
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    policy = model.make_model(seed)
    initial = model.tensor_digest(policy.state_dict())
    initial_record = folder / 'INITIALIZATION.json'
    if initial_record.exists():
        if read(initial_record)['initial_model_sha256'] != initial:
            raise ValueError('Seeded initialization differs on resume')
    else:
        atomic(initial_record, dict(seed=seed, initial_model_sha256=initial, contract_digest=contract['contract_sha256']))
    optimizer, scheduler = model.optimizer_and_scheduler(policy)
    train = data.Dataset(manifest, 'train')
    validation = data.Dataset(manifest, 'validation')
    sampler = model.Sampler([r['steps'] for r in train.rows], contract['sampler_seeds'][str(seed)])
    step, done_validations = 0, []
    candidates = sorted(folder.glob('recovery_*.pt'))
    if resume and candidates:
        path = candidates[-1]
        receipt = read(path.with_suffix('.json'))
        if receipt['sha256'] != data.sha(path):
            raise ValueError('Recovery checksum changed')
        payload = torch.load(path, map_location='cpu', weights_only=False)
        if payload['step'] != budget.state['completed_steps'][str(seed)] or payload['contract_digest'] != contract['contract_sha256']:
            raise Incomplete('Recovery cursor differs; no implicit replay')
        if smoke.recursive_hash(payload) != receipt['state_identity']:
            raise ValueError('Recovery state differs')
        policy.load_state_dict(payload['model'])
        optimizer.load_state_dict(payload['optimizer'])
        scheduler.load_state_dict(payload['scheduler'])
        sampler.restore(payload['sampler'])
        model.restore_rng(payload['rng'])
        restored_identity = smoke.state_identity(policy, optimizer, scheduler, sampler)
        if restored_identity != payload['training_identity']:
            raise ValueError('Loaded model/optimizer/scheduler/sampler/RNG differ')
        append(folder / 'RESTORES.jsonl', dict(step=payload['step'], state_identity=restored_identity,
                                             checkpoint_sha256=receipt['sha256']))
        step = payload['step']
        done_validations = payload['validation_steps']
        del payload
    elif budget.state['completed_steps'][str(seed)]:
        raise Incomplete('Existing progress requires explicit resume')
    last_save = time.monotonic()
    for current in range(step, contract['updates_each'] + 1):
        if stop_requested():
            save_state(folder, current, policy, optimizer, scheduler, sampler, contract, budget, done_validations)
            raise common_pause('STOP before next diagnostic/update')
        if current in contract['validation_steps'] and current not in done_validations:
            diagnostics(policy, validation, 'validation', current, folder, budget)
            done_validations.append(current)
            save_state(folder, current, policy, optimizer, scheduler, sampler, contract, budget, done_validations)
        if stop_requested():
            save_state(folder, current, policy, optimizer, scheduler, sampler, contract, budget, done_validations)
            raise common_pause('STOP observed at complete update/diagnostic boundary')
        if current == contract['updates_each']:
            diagnostics(policy, train, 'train_diagnostic', current, folder, budget)
            final = save_state(folder, current, policy, optimizer, scheduler, sampler, contract, budget, done_validations, final=True)
            result = dict(status='COMPLETE_FIXED5000_ENDPOINT', seed=seed, step=current,
                          initial_model_sha256=initial, final_sha256=final['sha256'], final_state_identity=final['state_identity'],
                          contract_digest=contract['contract_sha256'], sampler_exposure=sampler.state()['exposure'],
                          total_parameters=sum(p.numel() for p in policy.parameters()),
                          trainable_parameters=sum(p.numel() for p in policy.parameters() if p.requires_grad),
                          peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                          validation_steps=done_validations, no_test_or_selection=True)
            atomic(folder / 'RESULT.json', result)
            policy.cpu()
            del policy, optimizer, scheduler
            torch.cuda.empty_cache()
            budget.tick()
            return result
        budget.reserve(f'{seed}|update{current+1}', dict(updates=1, sampled_windows=16))
        metrics = model.update(policy, optimizer, scheduler, train, sampler, guard=budget.tick)
        budget.state['completed_steps'][str(seed)] = current + 1
        append(folder / 'TRAINING.jsonl', dict(step=current+1, **metrics))
        budget.commit()
        if (current+1) % 500 == 0 or time.monotonic() - last_save >= 600:
            save_state(folder, current+1, policy, optimizer, scheduler, sampler, contract, budget, done_validations)
            last_save = time.monotonic()
        if (current+1) % 100 == 0:
            print(json.dumps(dict(seed=seed, step=current+1, loss=metrics['stochastic_cvae_loss'], spent_s=budget.state['spent_s'])), flush=True)


class common_pause(Exception):
    pass


def admit_command(resume, contract):
    """Reject mistaken commands without changing a clean paused run."""
    if common.owner_alive(RUN):
        raise RuntimeError('Existing live owner')
    if (ROOT / 'STOP').exists():
        raise RuntimeError('Project STOP remains active')
    path = RUN / 'BUDGET.json'
    if not path.exists():
        if resume:
            raise ValueError('Resume requires an existing clean paused run')
        return
    state = read(path)
    if not resume:
        raise ValueError('Existing run: use explicit resume only from clean pause')
    if state['contract_digest'] != contract['contract_sha256'] or state['status'] != 'PAUSED' or state['session_open'] or state['pending']:
        raise Incomplete('Resume requires a matching clean PAUSED state')
    for seed in SEEDS:
        folder = RUN / str(seed)
        if (folder / 'RESULT.json').exists():
            if read(folder / 'RESULT.json')['final_sha256'] != data.sha(folder / 'final.pt'):
                raise ValueError('Completed seed endpoint changed')
            continue
        checkpoints = sorted(folder.glob('recovery_*.pt'))
        if checkpoints:
            receipt = read(checkpoints[-1].with_suffix('.json'))
            if receipt['step'] != state['completed_steps'][str(seed)] or receipt['sha256'] != data.sha(checkpoints[-1]):
                raise Incomplete('Clean resume checkpoint/cursor mismatch')
        elif state['completed_steps'][str(seed)]:
            raise Incomplete('Recovery checkpoint missing')


def run(resume=False):
    contract = read(PLAN / 'CONTRACT.json')
    if (RUN / 'INCOMPLETE.json').exists():
        raise Incomplete('Preserve prior incomplete attempt; no automatic replay')
    acceptance = read(PLAN / 'LOCAL_ACCEPTANCE.json')
    if acceptance.get('contract_digest') != contract['contract_sha256'] or not acceptance.get('accepted'):
        raise ValueError('Formal local acceptance missing')
    if (RUN / 'ENDPOINTS_SEALED.json').exists():
        raise FileExistsError('Both endpoints already sealed; do not retrain')
    admit_command(resume, contract)
    verify_sources(contract['source_manifest'])
    # Explicit resume acknowledges only this run-scoped STOP, preserving root STOP.
    if resume and (RUN / 'STOP').exists():
        if common.owner_alive(RUN):
            raise RuntimeError('Cannot resume a live owner')
        request = (RUN / 'STOP').read_bytes()
        archive = RUN / 'control_history'
        archive.mkdir(exist_ok=True)
        (archive / f'{time.time_ns()}_STOP.txt').write_bytes(request)
        (RUN / 'STOP').unlink()
    budget = None
    with common.worker_session(RUN, stage='short01-act-formal-training', device='cuda'):
        try:
            budget = Budget(contract, 'preparation')
            atomic(RUN / 'MANIFEST.json', dict(contract_digest=contract['contract_sha256'], scope='FIXED_ACT_TRAINING_ONLY'))
            verify_sources(contract['source_manifest'])
            budget.tick(force=True)
            results = []
            for seed in SEEDS:
                if stop_requested():
                    raise common_pause('STOP before entering next seed')
                budget.tick()
                budget.stage = 'train' + str(seed)
                results.append(train_seed(seed, contract, budget, resume=resume))
            for result in results:
                if result['step'] != 5000 or result['final_sha256'] != data.sha(RUN / str(result['seed']) / 'final.pt'):
                    raise ValueError('Endpoint seal mismatch')
            budget.tick(force=True)
            provisional = dict(contract_digest=contract['contract_sha256'], endpoints=results,
                               no_retained_test_opened=True, sealed_utc=common.now_utc())
            atomic(RUN / 'ENDPOINTS_PROVISIONAL.json', provisional)
            budget.tick(force=True)
            budget.close('TRAINING_COMPLETE_BOTH_ENDPOINTS_SEALED')
            # Atomic rename publishes only a budget-qualified completed seal.
            os.replace(RUN / 'ENDPOINTS_PROVISIONAL.json', RUN / 'ENDPOINTS_SEALED.json')
            atomic(RUN / 'RESULT.json', dict(status='COMPLETE', scope='FIXED_ACT_TRAINING_ONLY',
                   contract_digest=contract['contract_sha256'], endpoints=results))
            atomic(RUN / 'PIPELINE_STATE.json', dict(status='COMPLETE', scope='FIXED_ACT_TRAINING_ONLY', contract_digest=contract['contract_sha256']))
            budget.tick(force=True)
            budget.close('TRAINING_COMPLETE_BOTH_ENDPOINTS_SEALED')
        except common_pause as error:
            budget.close('PAUSED')
            atomic(RUN / 'PAUSE_RESULT.json', dict(reason=str(error), contract_digest=contract['contract_sha256']))
        except BaseException as error:
            if budget:
                budget.close('INCOMPLETE')
            if (RUN / 'ENDPOINTS_SEALED.json').exists():
                os.replace(RUN / 'ENDPOINTS_SEALED.json', RUN / 'ENDPOINTS_INCOMPLETE.json')
            atomic(RUN / 'PIPELINE_STATE.json', dict(status='INCOMPLETE', scope='FIXED_ACT_TRAINING_ONLY', contract_digest=contract['contract_sha256']))
            if (RUN / 'RESULT.json').exists():
                os.replace(RUN / 'RESULT.json', RUN / 'RESULT_INCOMPLETE.json')
            atomic(RUN / 'INCOMPLETE.json', dict(error_type=type(error).__name__, error=str(error), no_automatic_retry=True))
            raise


def status(watch=False):
    while True:
        os.system('cls' if os.name == 'nt' else 'clear') if watch else None
        print(json.dumps(read(RUN / 'STATUS.json'), indent=2) if (RUN / 'STATUS.json').exists() else 'Not started')
        if not watch:
            return
        # Monitor is read-only; Ctrl+C closes observation without changing worker.
        time.sleep(5)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare', 'run', 'resume', 'pause', 'status', 'monitor'])
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare()
    elif args.command in ('run', 'resume'):
        run(resume=args.command == 'resume')
    elif args.command == 'pause':
        RUN.mkdir(exist_ok=True)
        atomic(RUN / 'STOP', dict(source='explicit operator pause', requested_utc=common.now_utc()))
    else:
        status(watch=args.command == 'monitor')
