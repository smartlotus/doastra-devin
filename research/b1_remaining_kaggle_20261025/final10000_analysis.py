"""Fixed accepted 0..10000 prefix; reads small evidence, never loads model state."""
import hashlib
import json
import tarfile
from research.b1_remaining_kaggle_20261025.archive_retention import binding
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / '.runtime/b1_remaining_kaggle_20261025/formal_batch001'
OUT = ROOT / 'reports/b1_remaining_kaggle_20261025/SEED886102_FINAL10000_ANALYSIS_001'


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
    commits = {r['index']: r for r in controller['committed_units'] if r['index'] <= 10}
    if sorted(commits) != list(range(11)):
        raise ValueError('Original unit010 not yet controller-committed; no report produced')
    units, history = [], []
    for index in range(11):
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
    # Revalidate original final receipt/controller/source/release identity, without
    # reading state.pt or rehashing the large archive already verified by root.
    final_binding = binding(10, require_archive=False)
    final_receipt = read(BASE/'unit010/export/B1_PREDECESSOR_ACCEPTANCE.json')
    if (final_receipt['cumulative_model_step'] != 10000
            or final_receipt['unit']['end_step'] != 10000
            or sum(u['updates'] for u in units) != 10000
            or final_binding['sha256'] != units[-1]['prior_accepted_archive_sha256']):
        raise ValueError('Original fixed-final acceptance differs')
    return dict(status='FIXED_FINAL10000_ACCEPTED_DESCRIPTIVE_ANALYSIS', accepted_updates=10000,
        original_campaign_remaining_updates_at_this_prefix=30000, new_native_episodes=0,
        denominators=dict(training_episodes=len(contract['data']['base30_ids']),
            monitoring_episodes=len(contract['data']['validation_ids']), monitoring_role=contract['validation_source_and_role'],
            fixed_anchors_per_episode=4, action_channels=4, predicted_chunk_steps=16,
            loss_denominator='Non-padding tokens times four action channels; not 36 independent episodes',
            new_seed_realizations=1, historical_seed_realizations=1, fixed_new_curve_points=11),
        comparison=comparison, units=units, timing_totals=totals, host_transfer_s=None,
        final_acceptance=dict(binding=final_binding,receipt=final_receipt,
            fresh_full_byte_reverification=False,small_original_identity_revalidation=True),
        fixed_final_comparison=dict(step=10000,old_l1=oldcurve[10000],new_l1=newcurve[10000],
            new_minus_old=newcurve[10000]-oldcurve[10000],relative_difference=newcurve[10000]/oldcurve[10000]-1,
            step9000_to10000_relative_reduction=1-newcurve[10000]/newcurve[9000]),
        reduction_from_initial=(newcurve[0]-newcurve[10000])/newcurve[0],
        fixed_step_findings=dict(step9000_relative_excess_over_old=newcurve[9000]/oldcurve[9000]-1,
            step7000_to9000_relative_decrease=1-newcurve[9000]/newcurve[7000],
            step8000_new_minus_old=newcurve[8000]-oldcurve[8000],
            step9000_new_minus_old=newcurve[9000]-oldcurve[9000],
            step4000_to5000_relative_increase=newcurve[5000]/newcurve[4000]-1,
            step5000_to9000_relative_decrease=1-newcurve[9000]/newcurve[5000]),
        source_sha256=sources, historical_source_tier='Existing recovered fixed curve; no model deserialization or fresh provider verification',
        verification='All 33 selected small tar members hashed against archive listings; archive size and original committed acceptance identities matched. Large archive/model byte hashes are inherited from original acceptance, not recomputed.',
        limitations=['Two realized trajectories; seed is confounded with provider/runtime and continuous versus segmented execution.',
            'Historical monitor only, no selection, no independent confirmation or significance claim.',
            'No new native episodes; old dose30 seed886101 240-control failure remains historical.',
            'Nested worker/update timers must not be added to outer phase totals.',
            'Host transfer unknown; queue/startup/poll residual and setup are not pure transfer.',
            'Fixed prefix ignores units011+ even if controller later advances; no live status claim.'])


def render(result):
    final=result['fixed_final_comparison'];t=result['timing_totals']
    direction='higher' if final['new_minus_old']>0 else 'lower' if final['new_minus_old']<0 else 'equal'
    lines=['# B1 dose30 seed886102: fixed final10000 analysis','',
        f"At the original fixed10000 endpoint, seed886102 normalized monitoring L1 is {final['new_l1']:.9f}, versus {final['old_l1']:.9f} for historical seed886101. The new realized loss is {direction}: difference {final['new_minus_old']:+.9f}, relative difference {final['relative_difference']:+.2%}. No earlier checkpoint is substituted.",'',
        '| Fixed step | Historical seed886101 | New seed886102 | New minus old |','|---:|---:|---:|---:|']
    for row in result['comparison']:
        lines.append(f"| {row['step']} | {row['old_l1']:.9f} | {row['new_l1']:.9f} | {row['new_minus_old']:+.9f} |")
    lines += ['',f"The final value is {result['reduction_from_initial']:.2%} below new-seed initialization; the9000→10000 relative reduction is {final['step9000_to10000_relative_reduction']:.2%}. Retain both spikes:4000→5000 was0.169575→0.271825;7000→8000→9000 was0.140518→0.151134→0.207893. A subsequent reduction does not erase those fluctuations, explain their cause or establish stable behavior.",'',
        'These are two realized same-dose training curves. Seed, provider/runtime and continuous versus segmented execution differ, so the difference is not an isolated causal seed effect or a variance estimate. Thirty training trajectories and nine historical monitoring trajectories underlie this comparison. Monitoring uses four fixed anchors per trajectory,16-step chunks and four normalized action channels; the masked L1 denominator is non-padding tokens times four channels. Eleven points are repeated measurements of one realization, not eleven independent seeds. No per-trajectory uncertainty or independent confirmation is available.','',
        'Original final acceptance is present for unit010/kernel140907359/version1, and its exact controller operation, source, release, receipt identity and archive listing were independently revalidated. All33 selected small tar members across unit000..010 passed member hashes; update-return counts sum to10000 and histories are prefix-consistent. The full archive/capsule byte verification is inherited from the original accepted evidence and root verification; this script does not load state.pt, rematerialize cache, or freshly hash the large archive.','',
        '| Unit | Update loop s | Worker s | Setup s | Non-overlapping outer phases s |','|---:|---:|---:|---:|---:|']
    for unit in result['units']:
        x=unit['timing'];lines.append(f"| {unit['index']:03d} | {x['update_loop_s']:.3f} | {x['worker_s']:.3f} | {x['setup_s']:.3f} | {x['outer_sum_s']:.3f} |")
    lines += ['',f"Cumulative update loop={t['update_loop_s']:.3f}s; worker={t['worker_s']:.3f}s; setup={t['setup_s']:.3f}s; non-overlapping outer phases={t['outer_sum_s']:.3f}s. Construction/restore={t['restore_construct_s']:.3f}s, validation={t['validation_s']:.3f}s and local save={t['save_s']:.3f}s are nested within worker time. Outer totals add setup, input verification, owned child and archive phases only.",'',
        'Host transfer remains UNKNOWN. Send-to-COMPLETE residual mixes queue, startup, provider overhead and polling, excluding subsequent download/recovery; it is not a transfer measurement or total delivery duration. No speedup against the historical provider is inferred.','',
        'Scientific status: one of four originally remaining models has reached its fixed10000 updates;30000 scheduled updates remain for the other three at this fixed-prefix snapshot. This does not claim the whole six-model experiment or registered evaluation is complete. New native episodes=0. No new evidence establishes grasp, lift, placement, task success or independent generalization. The original seed886101 single240-control development failure remains negative evidence for that historical model and is not attributed to this new model.','',
        'Continue the original schedule, fixed endpoints and registered paired dose/seed/native analysis; no new seed, budget, threshold or checkpoint selection is introduced. The final monitor answers fitting, not student behavior.','',
        'Reproduce: `python -B -m research.b1_remaining_kaggle_20261025.final10000_analysis`. Two in-memory computations must match before report writing. Inputs are existing small receipts and tar members; no provider, GPU, model, raw-cache restore or shared-state writes. Root handles backup.']
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    result=compute()
    assert result==compute(),'Fixed-final evidence changed during analysis'
    OUT.with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    OUT.with_suffix('.md').write_text(render(result),encoding='utf-8')
    print(json.dumps(dict(final=result['fixed_final_comparison'],timing=result['timing_totals'],reduction=result['reduction_from_initial'])))

