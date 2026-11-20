"""Fixed accepted 0..9000 prefix; reads small evidence, never loads model state."""
import hashlib
import json
import tarfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / '.runtime/b1_remaining_kaggle_20261025/formal_batch001'
OUT = ROOT / 'reports/b1_remaining_kaggle_20261025/PREFIX9000_ANALYSIS_001'


def compute():
    sources = {}
    def read(path):
        path = Path(path)
        raw = path.read_bytes()
        sources[str(path.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)
    old = read(ROOT/'reports/b1_remaining_kaggle_20261025/HISTORICAL_DOSE30_CURVE_002.json')
    contract = read(ROOT/'.runtime/b1_remaining_kaggle_20261025/original_inputs001/cubeplace_contract.json')
    oldcurve = {r['step']: r['l1'] for r in old['historical_validation_history']}
    assert sorted(oldcurve) == list(range(0, 10001, 1000))
    # Bind only committed prefix rows: later legitimate controller progress is irrelevant.
    controller = json.loads((BASE/'controller.json').read_bytes())
    commits = {r['index']: r for r in controller['committed_units'] if r['index'] <= 9}
    if sorted(commits) != list(range(10)):
        raise ValueError('Original unit009 not yet controller-committed; no report produced')
    units, history = [], []
    for index in range(10):
        unit = BASE/f'unit{index:03d}'
        accepted = read(unit/'lifecycle/HOST_ACCEPTANCE.json')
        commit = read(unit/'lifecycle/COMMIT_EVIDENCE.json')
        assert accepted['receipt_sha256'] == commits[index]['receipt_sha256'] == commit['receipt_sha256']
        archive = Path(accepted['archive'])
        listing = read(archive.parent/'ARCHIVE.json')
        assert listing['sha256'] == accepted['archive_sha256'] == commits[index]['archive_sha256']
        assert archive.stat().st_size == listing['bytes'] == accepted['archive_bytes']
        member_hashes = {}
        with tarfile.open(archive) as tar:
            def member(name):
                entry = tar.getmember(name)
                assert entry.size < 4_000_000, 'Small evidence only'
                raw = tar.extractfile(entry).read()
                h = hashlib.sha256(raw).hexdigest()
                assert h == listing['members'][name]
                member_hashes[name] = h
                return raw
            end = json.loads(member('result/TERMINAL.json'))
            child = json.loads(member('CHILD_EXIT.json'))
            events = [json.loads(line) for line in member('result/EVENTS.jsonl').splitlines() if line]
        spec = end['unit']
        assert spec['model']['id'] == 'dose30_seed886102' and spec['end_step'] == index*1000
        assert end['capsule']['sha256'] == commits[index]['capsule_sha256']
        assert end['validation_history'][:len(history)] == history
        history = end['validation_history']
        assert [r['step'] for r in history] == list(range(0, index*1000+1, 1000))
        starts = [e for e in events if e['event'] == 'UPDATE_STARTED']
        returns = [e for e in events if e['event'] == 'UPDATE_RETURNED']
        assert len(returns) == end['update_returns'] == spec['optimizer_updates'] == (1000 if index else 0)
        named = {e['event']: e for e in events if not e['event'].startswith('UPDATE_')}
        timing = dict(worker_s=end['elapsed_s'], owned_child_s=child['elapsed_seconds'],
            restore_construct_s=(starts[0]['elapsed_s'] if starts else named['VALIDATION_STARTED']['elapsed_s'])-named['CONSTRUCTION_STARTED']['elapsed_s'],
            update_loop_s=returns[-1]['elapsed_s']-starts[0]['elapsed_s'] if returns else 0,
            update_calls_s=sum(e['metrics']['elapsed_s'] for e in returns),
            validation_s=named['VALIDATION_RETURNED']['elapsed_s']-named['VALIDATION_STARTED']['elapsed_s'],
            save_s=named['LOCAL_CAPSULE_SAVED']['elapsed_s']-named['VALIDATION_RETURNED']['elapsed_s'])
        for phase in ('setup', 'input-verification', 'archive-operation'):
            timing[phase+'_s'] = read(archive.parent/phase/'CHILD_EXIT.json')['elapsed_seconds']
        timing['outer_sum_s'] = sum(timing[k] for k in ('setup_s','input-verification_s','owned_child_s','archive-operation_s'))
        send = read(unit/'lifecycle/SDK_SEND_ATTEMPT.json')['observed_utc']
        complete = read(unit/'BATCH_OBSERVATION.json')['observed_utc']
        timing['send_to_complete_observation_s'] = (datetime.fromisoformat(complete)-datetime.fromisoformat(send)).total_seconds()
        timing['unattributed_interval_s'] = timing['send_to_complete_observation_s']-timing['outer_sum_s']
        timing['host_transfer_s'] = None
        units.append(dict(index=index, updates=len(returns), timing=timing,
            archive=str(archive.relative_to(ROOT)), prior_accepted_archive_sha256=listing['sha256'],
            small_member_sha256=member_hashes, committed=commits[index]))
    newcurve = {r['step']: r['l1'] for r in history}
    comparison = [dict(step=s, old_l1=oldcurve[s], new_l1=newcurve.get(s),
        new_minus_old=newcurve[s]-oldcurve[s] if s in newcurve else None) for s in oldcurve]
    totals = {k: sum(u['timing'][k] for u in units) for k in units[0]['timing'] if k != 'host_transfer_s'}
    return dict(status='FIXED_ACCEPTED_PREFIX9000_DESCRIPTIVE_ANALYSIS', accepted_updates=9000,
        original_campaign_remaining_updates_at_this_prefix=31000, new_native_episodes=0,
        denominators=dict(training_episodes=len(contract['data']['base30_ids']),
            monitoring_episodes=len(contract['data']['validation_ids']), monitoring_role=contract['validation_source_and_role'],
            fixed_anchors_per_episode=4, action_channels=4, predicted_chunk_steps=16,
            loss_denominator='Non-padding tokens times four action channels; not 36 independent episodes',
            new_seed_realizations=1, historical_seed_realizations=1, fixed_new_curve_points=10),
        comparison=comparison, units=units, timing_totals=totals, host_transfer_s=None,
        reduction_from_initial=(newcurve[0]-newcurve[9000])/newcurve[0],
        fixed_step_findings=dict(step9000_relative_excess_over_old=newcurve[9000]/oldcurve[9000]-1,
            step7000_to9000_relative_decrease=1-newcurve[9000]/newcurve[7000],
            step8000_new_minus_old=newcurve[8000]-oldcurve[8000],
            step9000_new_minus_old=newcurve[9000]-oldcurve[9000],
            step4000_to5000_relative_increase=newcurve[5000]/newcurve[4000]-1,
            step5000_to9000_relative_decrease=1-newcurve[9000]/newcurve[5000]),
        source_sha256=sources, historical_source_tier='Existing recovered fixed curve; no model deserialization or fresh provider verification',
        verification='All 30 selected small tar members hashed against archive listings; archive size and original committed acceptance identities matched. Large archive/model byte hashes are inherited from original acceptance, not recomputed.',
        limitations=['Two realized trajectories; seed is confounded with provider/runtime and continuous versus segmented execution.',
            'Historical monitor only, no selection, no independent confirmation or significance claim.',
            'No new native episodes; old dose30 seed886101 240-control failure remains historical.',
            'Nested worker/update timers must not be added to outer phase totals.',
            'Host transfer unknown; queue/startup/poll residual and setup are not pure transfer.',
            'Fixed prefix ignores units010+ even if controller later advances; no live status claim.'])


def render(r):
    t = r['timing_totals']
    late = r['fixed_step_findings']
    direction = 'lower' if late['step9000_new_minus_old'] < 0 else 'higher' if late['step9000_new_minus_old'] > 0 else 'equal'
    late_direction = 'decrease' if late['step7000_to9000_relative_decrease'] >= 0 else 'increase'
    lines = ['# B1 fixed 9000-update prefix analysis', '',
        'Scope: committed unit000..009, dose30/seed886102, 9000 accepted updates. All later units are excluded. No cloud call, model loading or run mutation.', '',
        '| Step | Seed886101 L1 | Seed886102 L1 | New minus old |', '|---:|---:|---:|---:|']
    for x in r['comparison']:
        new = 'not in prefix' if x['new_l1'] is None else f"{x['new_l1']:.9f}"
        delta = 'unknown' if x['new_minus_old'] is None else f"{x['new_minus_old']:+.9f}"
        lines.append(f"| {x['step']} | {x['old_l1']:.9f} | {new} | {delta} |")
    lines += ['', f"At the fixed9000 endpoint the new realization has {direction} monitoring loss than the original same-step realization: new-minus-old={late['step9000_new_minus_old']:+.9f} (relative difference {late['step9000_relative_excess_over_old']:+.2%}). Its step7000→9000 relative {late_direction} is {abs(late['step7000_to9000_relative_decrease']):.2%}. This answers the observed late-prefix fitting comparison, not whether the new seed is intrinsically better. The current late prefix does not show improvement over the original same-step curve; both8000 and9000 are higher, and new-seed loss rises at each of these two boundaries. This observation does not establish the cause or justify changing the frozen final endpoint.", '',
        f"New-seed monitoring L1 falls {r['reduction_from_initial']:.2%} from initialization to step9000. These are realized same-dose fitting differences, not an isolated causal seed effect. The curves change ordering; no universal seed winner or population variance estimate follows. Per-episode errors and independent replication are unavailable. Keep every fixed step and the original final10000 selection rule; do not select an earlier minimum.", '',
        f"The new curve is not monotonic: step4000→5000 rises {late['step4000_to5000_relative_increase']:.2%}, then step5000→9000 falls {late['step5000_to9000_relative_decrease']:.2%}. Preserve the spike; the subsequent decrease does not establish its cause, absence of instability, or closed-loop recovery.", '',
        f"Denominators: {r['denominators']['training_episodes']} training episodes; {r['denominators']['monitoring_episodes']} historical monitoring episodes, four fixed anchors per episode,16-step predicted chunks and four normalized action channels. Masked L1 divides by non-padding tokens times four channels, not by an invented independent sample count. Ten new fixed-step points belong to one training realization; they are not ten seeds. The other curve is one historical seed. No per-episode uncertainty is available.", '',
        '| Unit | Update loop s | Worker s | Setup s | Measured outer phases s |', '|---:|---:|---:|---:|---:|']
    for u in r['units']:
        x=u['timing']; lines.append(f"| {u['index']:03d} | {x['update_loop_s']:.3f} | {x['worker_s']:.3f} | {x['setup_s']:.3f} | {x['outer_sum_s']:.3f} |")
    lines += ['', f"Cumulative update-loop time: {t['update_loop_s']:.3f}s; worker: {t['worker_s']:.3f}s; setup: {t['setup_s']:.3f}s; measured non-overlapping outer phases: {t['outer_sum_s']:.3f}s. Setup/worker ratio is {t['setup_s']/t['worker_s']:.3f}. Construction/restore totals {t['restore_construct_s']:.3f}s; validation {t['validation_s']:.3f}s; local save {t['save_s']:.3f}s. These latter timers are inside worker time, not additional charges.", '',
        'Outer phases sum setup, input/predecessor verification, owned child and archive. Host upload/download times remain UNKNOWN. Send-to-COMPLETE residual combines queue, startup, provider overhead and polling; it excludes later download recovery and cannot measure total delivery latency. No cross-provider speedup is inferred from historical continuous training.', '',
        'Scientific reading: continued supervised fitting contradicts total optimization failure, but does not distinguish representation limits, supervision mismatch or closed-loop distribution shift. There are zero new native episodes and no new evidence of grasp, lift or placement. The preserved old seed886101 dose30 single development episode failed after240 controls; it neither predicts the new seed outcome nor disappears because L1 falls.', '',
        'Next: preserve the original four-model/40000-update schedule and fixed-final10000 endpoints. At this prefix 31000 updates remain in that schedule. Registered paired dose/seed analysis and native evaluation are still needed; this analysis adds no budget, seed, threshold, experiment or admission.', '',
        'Reproduce with `python -B -m research.b1_remaining_kaggle_20261025.prefix9000_analysis`. A second in-memory compute is asserted identical before writing the two reports. Inputs are small JSON/log members, with per-member hashes and prior acceptance identities retained in JSON. No archive-wide or checkpoint hash is freshly recomputed and no model is deserialized. Root owns backup.']
    return '\n'.join(lines)+'\n'


if __name__ == '__main__':
    result = compute()
    assert result == compute(), 'Fixed prefix changed during analysis'
    OUT.with_suffix('.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    OUT.with_suffix('.md').write_text(render(result), encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('comparison','timing_totals','reduction_from_initial')}))
