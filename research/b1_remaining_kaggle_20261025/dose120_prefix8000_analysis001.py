"""Read accepted fixed-step curves; no model load, replay or controller write."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tarfile

from .archive_retention import ROOT, binding, read, sha

OUT = ROOT / 'reports/b1_remaining_kaggle_20261025/dose120_prefix8000_analysis001'


def compute():
    curves, evidence = {}, []
    for index, dose in ((8, 30), (19, 120)):
        bound = binding(index, require_archive=True)
        archive = ROOT / bound['archive']
        manifest = read(ROOT / bound['archive_manifest'])
        checked = {}
        with tarfile.open(archive, 'r:') as tar:
            def member(name):
                item = tar.getmember(name)
                assert item.isfile() and item.size < 5_000_000
                raw = tar.extractfile(item).read()
                digest = hashlib.sha256(raw).hexdigest()
                assert digest == manifest['members'][name]
                checked[name] = digest
                return raw
            terminal = json.loads(member('result/TERMINAL.json'))
            events = [json.loads(line) for line in member('result/EVENTS.jsonl').splitlines() if line]
        assert terminal['unit']['model'] == dict(id=f'dose{dose}_seed886102', dose=dose, seed=886102)
        assert terminal['unit']['end_step'] == 8000
        assert terminal['capsule']['sha256'] == manifest['members']['result/state.pt']
        assert terminal['update_returns'] == 1000
        starts = [e for e in events if e['event'] == 'UPDATE_STARTED']
        ends = [e for e in events if e['event'] == 'UPDATE_RETURNED']
        assert len(starts) == len(ends) == 1000
        history = terminal['validation_history']
        assert [row['step'] for row in history] == list(range(0, 8001, 1000))
        curves[dose] = {row['step']: row['l1'] for row in history}
        evidence.append(dict(binding=bound, small_member_sha256=checked,
            worker_seconds=terminal['elapsed_s'], update_loop_seconds=ends[-1]['elapsed_s']-starts[0]['elapsed_s']))

    prior_path = ROOT / 'reports/b1_remaining_kaggle_20261025/dose120_prefix5000_analysis001/ANALYSIS.json'
    old30_path = ROOT / 'reports/b1_remaining_kaggle_20261025/HISTORICAL_DOSE30_CURVE_002.json'
    old120_path = ROOT / 'reports/b1_remaining_kaggle_20261025/SEED886102_PREFIX_ANALYSIS_001.json'
    prior = read(prior_path)
    for row in prior['rows']:
        for dose in (30, 120):
            assert row[f'seed886102_dose{dose}'] == curves[dose][row['step']]
    old30 = {v['step']: v['l1'] for v in read(old30_path)['historical_validation_history']}
    old120 = {v['step']: v['l1'] for v in read(old120_path)['historical_dose120']['validation_history']}
    rows = []
    for step in range(0, 8001, 1000):
        a, b, oa, ob = curves[30][step], curves[120][step], old30[step], old120[step]
        rows.append(dict(step=step, new30=a, new120=b, old30=oa, old120=ob,
                         new_dose_relative=b/a-1, old_dose_relative=ob/oa-1))
    return dict(status='FIXED_PREFIX8000_FULL_ARCHIVES_VERIFIED_NOT_NATIVE', rows=rows,
        evidence=evidence, inherited_historical_sources={p.relative_to(ROOT).as_posix(): sha(p)
                    for p in (prior_path, old30_path, old120_path)},
        new_dose120_lower=sum(r['new120'] < r['new30'] for r in rows[1:]),
        old_dose120_lower=sum(r['old120'] < r['old30'] for r in rows[1:]),
        new_dose120_change_5000_to8000=curves[120][8000]/curves[120][5000]-1,
        new_dose30_change_5000_to8000=curves[30][8000]/curves[30][5000]-1,
        scope=dict(formal_updates_added=0, model_loads=0, native_calls=0, provider_calls=0),
        limits=['Repeated checkpoints are dependent observations, not independent trials.',
                'Historical curves use their previously verified reports; historical full state not reloaded.',
                'Dose changes coverage and exposure together; historical/new runs also differ in runtime.',
                'No checkpoint selection, statistical significance or closed-loop capability claim.'])


def render(result):
    lines = ['# B1 fixed 0–8000 monitoring comparison', '',
        'Both new-seed endpoint archives were freshly fully hashed, and their terminal/event members verified. '
        'The recorded 0–5000 histories match the earlier report exactly. No training or native evaluation was run.', '',
        '| Step | Old 30 | Old 120 | New 30 | New 120 | New 120 versus 30 |',
        '|---:|---:|---:|---:|---:|---:|']
    for row in result['rows']:
        lines.append(f"| {row['step']} | {row['old30']:.9f} | {row['old120']:.9f} | "
                     f"{row['new30']:.9f} | {row['new120']:.9f} | {row['new_dose_relative']:+.2%} |")
    last = result['rows'][-1]
    lines += ['', f"At fixed8000 the new-seed dose120 loss is {last['new_dose_relative']:+.2%} relative to dose30. "
        f"Dose120 is lower at {result['new_dose120_lower']}/8 post-initial points for the new seed, "
        f"and {result['old_dose120_lower']}/8 for the historical seed.", '',
        f"From5000 to8000, new dose120 changes {result['new_dose120_change_5000_to8000']:+.2%}, "
        f"and dose30 changes {result['new_dose30_change_5000_to8000']:+.2%}. "
        'All fixed points, including adverse spikes, are retained.', '',
        'The scientific question remains whether coverage improves student behavior across seeds. '
        'These aggregate masked action losses do not establish grasp, lift, placement or generalization. '
        'The same nine monitoring episodes/four anchors are reused across checkpoints, so the points cannot '
        'serve as independent statistical samples. Quantity, content and exposure are confounded; '
        'historical versus segmented runs additionally differ in runtime.', '',
        'Keep the registered final10000 endpoints and six-model paired evaluation. The next useful budget '
        'is the already-planned remaining seeds and closed-loop behavior comparison, not another monitoring '
        'qualification or a minimum-loss checkpoint substitution.', '']
    return '\n'.join(lines)


if __name__ == '__main__':
    result = compute()
    assert result == compute(), 'Fixed evidence changed during independent recomputation'
    OUT.mkdir(exist_ok=False)
    (OUT / 'ANALYSIS.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    (OUT / 'ANALYSIS.md').write_text(render(result), encoding='utf-8')
    (OUT / 'VALIDATION.json').write_text(json.dumps(dict(status='TWO_COMPUTATIONS_IDENTICAL',
        observed_utc=datetime.now(timezone.utc).isoformat(), source_sha256=sha(__file__),
        report_sha256=sha(OUT/'ANALYSIS.json'), full_archives_checked=2,
        model_loads=0, native_calls=0, provider_calls=0), indent=2)+'\n', encoding='utf-8')
    print(json.dumps(dict(rows=result['rows'], new_lower=result['new_dose120_lower'], old_lower=result['old_dose120_lower'])))
