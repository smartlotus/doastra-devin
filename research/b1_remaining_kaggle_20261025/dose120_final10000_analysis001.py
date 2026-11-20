"""Fixed final10000 comparison from accepted archives; no model or provider calls."""
from datetime import datetime, timezone
import hashlib
import json
import math
import tarfile

from .archive_retention import ROOT, binding, read, sha

OUT = ROOT / 'reports/b1_remaining_kaggle_20261025/dose120_final10000_analysis001'


def compute():
    curves, evidence = {}, []
    for offset, dose in ((0, 30), (11, 120)):
        previous = []
        for segment in range(11):
            index = offset + segment
            bound = binding(index, require_archive=segment == 10)
            manifest = read(ROOT / bound['archive_manifest'])
            checked = {}
            with tarfile.open(ROOT / bound['archive'], 'r:') as tar:
                def member(name):
                    entries = [m for m in tar.getmembers() if m.name == name]
                    assert len(entries) == 1 and entries[0].isfile() and entries[0].size < 5_000_000
                    raw = tar.extractfile(entries[0]).read()
                    checked[name] = hashlib.sha256(raw).hexdigest()
                    assert checked[name] == manifest['members'][name]
                    return raw
                terminal = json.loads(member('result/TERMINAL.json'))
                events = [json.loads(line) for line in member('result/EVENTS.jsonl').splitlines() if line]
            unit = terminal['unit']
            assert unit['model'] == dict(id=f'dose{dose}_seed886102', dose=dose, seed=886102)
            assert unit['id'] == bound['unit_id']
            assert unit['end_step'] == segment * 1000
            assert unit['start_step'] == max(0, (segment-1)*1000)
            assert terminal['status'] == 'UNIT_LOCAL_COMPLETE_PENDING_PROVIDER'
            assert terminal['capsule']['sha256'] == manifest['members']['result/state.pt']
            updates = 1000 if segment else 0
            assert terminal['update_returns'] == terminal['update_attempts'] == updates
            starts = [e for e in events if e['event'] == 'UPDATE_STARTED']
            ends = [e for e in events if e['event'] == 'UPDATE_RETURNED']
            assert len(starts) == len(ends) == updates
            assert [e['step'] for e in ends] == list(range(unit['start_step']+1, unit['end_step']+1))
            assert all(e['unit_id'] == unit['id'] for e in starts + ends)
            history = terminal['validation_history']
            assert [r['step'] for r in history] == list(range(0, segment*1000+1, 1000))
            assert history[:-1] == previous
            assert all(math.isfinite(r['l1']) and r['l1'] > 0 for r in history)
            previous = history
            evidence.append(dict(binding=bound, full_archive_hashed=segment == 10,
                                 small_member_sha256=checked, updates_verified=updates))
        curves[dose] = {r['step']: r['l1'] for r in previous}
    reports = ROOT / 'reports/b1_remaining_kaggle_20261025'
    prior_path = reports / 'dose120_prefix8000_analysis001/ANALYSIS.json'
    old30_path = reports / 'HISTORICAL_DOSE30_CURVE_002.json'
    old120_path = reports / 'SEED886102_PREFIX_ANALYSIS_001.json'
    for r in read(prior_path)['rows']:
        assert r['new30'] == curves[30][r['step']] and r['new120'] == curves[120][r['step']]
    old30 = {r['step']: r['l1'] for r in read(old30_path)['historical_validation_history']}
    old120 = {r['step']: r['l1'] for r in read(old120_path)['historical_dose120']['validation_history']}
    rows = []
    for step in range(0, 10001, 1000):
        a, b = curves[30][step], curves[120][step]
        oa, ob = old30.get(step), old120.get(step)
        rows.append(dict(step=step, new30=a, new120=b, old30=oa, old120=ob,
                         new_dose_relative=b/a-1,
                         old_dose_relative=ob/oa-1 if oa is not None and ob is not None else None))
    missing = [r['step'] for r in rows if r['old_dose_relative'] is None]
    return dict(status='FIXED_FINAL10000_MONITOR_COMPARISON_NOT_NATIVE', rows=rows,
        historical_missing_steps=missing, evidence=evidence,
        historical_evidence_tier='Previously verified curve reports, freshly hashed; historical state not deserialized again',
        source_report_sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in (prior_path, old30_path, old120_path)},
        new_dose120_lower_steps=[r['step'] for r in rows[1:] if r['new_dose_relative'] < 0],
        old_dose120_lower_steps=[r['step'] for r in rows[1:] if r['old_dose_relative'] is not None and r['old_dose_relative'] < 0],
        scope=dict(full_endpoint_archives_hashed=2, segment_terminal_events_verified=22,
                   recorded_updates_verified=20000, new_updates=0, model_loads=0, native_calls=0, provider_calls=0))


def render(result):
    lines = ['# B1 fixed final10000 dose comparison', '',
        'Fresh full-byte SHA verification covered unit010 and unit021. Accepted source/commit bindings and '
        'manifest-bound terminal/events were checked for all 22 segments: 20000 recorded updates, exact '
        '0–10000 histories, and exact agreement with the prior 0–8000 report. Historical seed886101 curves '
        'are inherited from the identified, freshly hashed reports; their model states were not loaded.', '',
        '| Step | Old 30 | Old 120 | New 30 | New 120 | Old dose effect | New dose effect |',
        '|---:|---:|---:|---:|---:|---:|---:|']
    def number(v): return 'MISSING' if v is None else f'{v:.9f}'
    def percent(v): return 'MISSING' if v is None else f'{v:+.2%}'
    for r in result['rows']:
        lines.append('| ' + ' | '.join([str(r['step']), *[number(r[k]) for k in ('old30','old120','new30','new120')],
                                            percent(r['old_dose_relative']), percent(r['new_dose_relative'])]) + ' |')
    last = result['rows'][-1]
    lines += ['', f"At registered final10000, dose120 versus dose30 is {percent(last['new_dose_relative'])} "
        f"for seed886102 and {percent(last['old_dose_relative'])} for seed886101. "
        'The two observed final endpoints agree in direction, but the entire learning trajectories do not.', '',
        f"New-seed dose120 is lower at {len(result['new_dose120_lower_steps'])}/10 post-initial checkpoints; "
        f"historical dose120 is lower at {len(result['old_dose120_lower_steps'])}/10. "
        'The new-seed 6000-step reversal remains visible. Neither run is monotonic; the new dose30 spikes '
        'at 5000 and 9000, and dose120 worsens at 5000/6000 and 8000. No minimum-loss checkpoint replaces final10000.', '',
        'This supports only a descriptive final-endpoint benefit on the fixed monitoring loss for these two seeds. '
        'It weakens a claim that more data uniformly improves the whole optimization trajectory. It does not '
        'separate coverage, data content and per-example exposure: both doses use 10000 updates despite different '
        'training-set sizes. Historical and segmented runs also differ in runtime. With two seed pairs and the '
        'same nine monitoring episodes/four anchors reused at every checkpoint, checkpoint counts are not '
        'independent samples or a significance test. The monitor is not an independent confirmation set.', '',
        'Masked action L1 provides no evidence that a student learned grasp, lift, placement or closed-loop '
        'generalization. Those behaviors remain unmeasured here. Keep the original fixed endpoints and remaining '
        'registered seeds/paired evaluation; this analysis authorizes no new evaluation or budget. The useful '
        'next evidence is the already-planned behavior comparison, not another monitoring qualification.', '']
    return '\n'.join(lines)


if __name__ == '__main__':
    first = compute()
    assert first == compute(), 'Evidence changed during second independent computation'
    OUT.mkdir(exist_ok=False)
    (OUT/'ANALYSIS.json').write_text(json.dumps(first, indent=2)+'\n', encoding='utf-8')
    (OUT/'ANALYSIS.md').write_text(render(first), encoding='utf-8')
    (OUT/'VALIDATION.json').write_text(json.dumps(dict(status='TWO_COMPUTATIONS_IDENTICAL',
        observed_utc=datetime.now(timezone.utc).isoformat(), source_sha256=sha(__file__),
        report_sha256=sha(OUT/'ANALYSIS.json'), scope=first['scope']), indent=2)+'\n', encoding='utf-8')
    print(json.dumps(dict(final=first['rows'][-1], new_lower_steps=first['new_dose120_lower_steps'],
                         old_lower_steps=first['old_dose120_lower_steps'], missing=first['historical_missing_steps'])))
