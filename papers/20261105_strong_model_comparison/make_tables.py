"""Derive every quoted number for the strong-policy comparison paper.

Reads only existing project evidence; writes tables/*.tex and derived.json.
No model, physics, provider or training call.
"""
import argparse
import csv
import hashlib
import json
import math
import tarfile
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
TABLES = HERE / 'tables'

ACT_RAW = ROOT / 'reports/three_lines_completion_20261104/act/RAW48_ANALYSIS.json'
ACT_029 = ROOT / 'reports/three_lines_completion_20261104/act/continuation003/SCIENCE029.json'
ACT_030 = ROOT / 'reports/three_lines_completion_20261104/act/continuation003/ACCEPTANCE030.json'
ACT_031 = ROOT / 'reports/three_lines_completion_20261104/act/continuation004/ACCEPTANCE031.json'
ACT_DIR = ACT_RAW.parent
ACT_CONTRACT = Path('E:/doastraforgpt_three_lines_20261101/outputs/act031_native_recovery001/'
                    'act_cli_formal001_18fd19c127f2475aaa9365ec152b9f6d/formal_work/evaluation/CONTRACT.json')
PI0_INDEX = ROOT / 'reports/pi0_modelscope_amd_20261028/window5_closeout/CHECKPOINT_INDEX.json'
PI0_CSV = ROOT / 'reports/three_lines_completion_20261104/pi0/FINAL_BEHAVIOR.csv'
PI0_RECOMP = ROOT / 'reports/three_lines_completion_20261104/pi0/LOCAL_RECOMPUTATION.json'
OLD_CSV = ROOT / 'reports/20261019_l1_envelope_paper_closeout_v1/BEHAVIOR_COMPARISON.csv'
SMOL_ACCEPT = ROOT / 'reports/three_lines_completion_20261031/smolvla/recovery054_native/ACCEPTANCE054.json'
SMOL_ANALYSIS = ACT_DIR.parent / 'smol/final_analysis003/final_pilot_result001/ANALYSIS.json'
SMOL_RUN = Path(json.loads(SMOL_ACCEPT.read_text(encoding='utf8'))['source_output_root']) / 'runs/cloud'
SMOL_BUDGET = SMOL_RUN / 'BUDGET.json'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def act_source_group(label):
    if label.startswith('ACT historical counter '):
        return 'ACT historical counters'
    if label.startswith('ACT ') and label[4:7].isdigit():
        if label[8:] == 'trace rehash':
            return 'ACT trace rehashes'
        if label[8:] == 'batch' and label[4:7] != '029':
            return 'ACT native batch receipts'
    return None


def provenance_series_digest(items):
    """Bind the ordered logical source names and their full content digests."""
    return hashlib.sha256(json.dumps(sorted(items), separators=(',', ':')).encode('ascii')).hexdigest()


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return None
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def pct(x):
    return f'{100 * x:.1f}'


def act_acceptances(through=None):
    """Return the contiguous native acceptance chain, excluding prepared and collected batches."""
    paths = sorted(ACT_DIR.glob('continuation[0-9][0-9][0-9]/ACCEPTANCE[0-9][0-9][0-9].json'),
                   key=lambda p: p.name)
    paths = [p for p in paths if p.name >= 'ACCEPTANCE030.json'
             and (through is None or int(p.stem[-3:]) <= through)]
    assert paths[:2] == [ACT_030, ACT_031]
    for revision, path in enumerate(paths, 30):
        assert path.stem == f'ACCEPTANCE{revision:03d}', path
    if through is not None:
        assert int(paths[-1].stem[-3:]) == through, f'ACT revision {through:03d} is not accepted'
    return paths


def act_rows(paths):
    raw = read(ACT_RAW)
    rows = [dict(id=e['id'], model=e['model'], condition=e['condition'], root=e['root'],
                 success=bool(e['success']), steps=e['steps'], trajectory=e['trajectory_available'])
            for e in raw['episodes']]
    for r in read(ACT_029)['new_results']:
        rows.append(dict(id=r['id'], model=r['id'].split('/')[2], condition=r['id'].split('/')[1],
                         root=int(r['id'].split('/')[0]), success=bool(r['success']),
                         steps=r['controls'], trajectory=True, min_dxy_mm=r['min_dxy_mm']))
    unknown = set(raw['unknown'])
    contract = read(ACT_031)['contract_sha256']
    for path in paths:
        receipt = read(path)
        revision = path.stem.removeprefix('ACCEPTANCE')
        assert receipt['status'] == f'ROOT_ACT{revision}_EXACT_TERMINAL_NATIVE_EPISODES_VERIFIED', path
        assert receipt['remote_terminal_verified'] and receipt['contract_sha256'] == contract, path
        assert set(receipt['original_unknown_no_replay']) == unknown, path
        assert [c['unit'] for c in receipt['native_commits']] == receipt['completed_units'], path
        for c in receipt['native_commits']:
            r = c['row']
            assert r['id'] == c['unit'] and r['id'] not in unknown, path
            rows.append(dict(id=r['id'], model=r['model_id'], condition=r['condition'], root=r['root'],
                             success=bool(r['success']), steps=r['steps'], trajectory=True))
        assert receipt['formal_partition_after'] == dict(accepted=len(rows), unknown_no_replay=2,
                                                        known_unexecuted=382 - len(rows)), path
    assert len(rows) == len({r['id'] for r in rows})
    return rows, raw


def act_traces(rows, raw, acceptance_paths, trace_paths=None):
    by_id = {r['id']: r for r in rows}
    traces = {e['id']: (e['min_dxy'], e['position_reached'])
              for e in raw['episodes'] if e['trajectory_available']}
    receipts = {'029': ACT_DIR / 'ACCEPTANCE029.json'}
    receipts.update({p.stem[-3:]: p for p in acceptance_paths})
    sources = []
    if trace_paths is None:
        trace_paths = ACT_DIR.glob('continuation[0-9][0-9][0-9]/SCIENCE[0-9][0-9][0-9].json')
    for path in sorted(trace_paths):
        rev = path.stem[-3:]
        if rev not in receipts:
            continue
        receipt_path = receipts[rev]
        receipt = read(receipt_path)
        report = read(path)
        receipt_bytes = receipt_path.read_bytes()
        assert report['acceptance'] == dict(bytes=len(receipt_bytes),
                                             sha256=hashlib.sha256(receipt_bytes).hexdigest()), path
        assert [r['id'] for r in report['new_results']] == receipt['completed_units'], path
        for r in report['new_results']:
            unit = r['id']
            assert unit not in traces and by_id[unit]['success'] == r['success'], unit
            traces[unit] = (r['min_dxy_mm'] / 1000, r['position_ever'])
        sources.append((f'ACT {rev} trace rehash', path))
    return traces, sources


def validate_act_final(rows, raw, paths, traces):
    """Cross-check the independently reconstructed chain against the final delivery.

    This is a local evidence reconciliation, never a provider or science call.
    Every registered CSV row and every summary group/cost is checked. UNKNOWN
    rows retain empty outcomes/costs and historical missing traces stay missing.
    """
    if int(paths[-1].stem[-3:]) != 62:
        return None, []
    final = ACT_DIR / 'final_results'
    summary_path = final / 'ACT_SUMMARY.json'
    summary = read(summary_path)
    contract = read(ACT_CONTRACT)
    assert hashlib.sha256(json.dumps(contract, sort_keys=True, allow_nan=False).encode()).hexdigest() == summary['contract_sha256']
    assert summary['contract_sha256'] == read(paths[-1])['contract_sha256']
    assert summary['last_accepted'] == 62 and summary['original_denominator'] == 384
    assert summary['confirmatory_statistics_allowed'] is False
    assert summary['registered_confirmation'] == 'UNAVAILABLE_REQUIRES_ALL_384_VALID_OUTCOMES'
    assert summary['partition'] == dict(accepted=382, unknown_no_replay=2, known_unexecuted=0)
    assert set(summary['unknown_no_replay']) == set(raw['unknown'])
    assert summary['raw48_analysis'] == dict(bytes=ACT_RAW.stat().st_size,
                                           sha256=hashlib.sha256(ACT_RAW.read_bytes()).hexdigest())
    with (final / 'ACT_RESULTS.csv').open(encoding='utf8', newline='') as fh:
        result = list(csv.DictReader(fh))
    assert [r['id'] for r in result] == [r['id'] for r in contract['units']]
    by_id = {r['id']: r for r in rows}
    revisions = {c['unit']: int(p.stem[-3:]) for p in paths for c in read(p)['native_commits']}
    revisions.update({r['id']: 29 for r in read(ACT_029)['new_results']})
    originals = {c['unit']: c['row'] for p in [ACT_DIR / 'ACCEPTANCE029.json', *paths]
                 for c in read(p)['native_commits']}
    historical_sources = []
    native_costs = dict(controls=0, physics_steps=0, neural_queries=0)
    for p in [ACT_DIR / 'ACCEPTANCE029.json', *paths]:
        receipt = read(p)
        actual = {key: sum(c['row']['counters'][counter] for c in receipt['native_commits'])
                  for key, counter in (('controls', 'control_returned'), ('physics_steps', 'physics_returned'),
                                       ('neural_queries', 'query_entered'))}
        assert actual == receipt['costs_new'], p
        for key in native_costs:
            native_costs[key] += actual[key]
    assert native_costs == summary['native_spend_since_029']
    for unit, r in zip(contract['units'], result):
        for key in ('root', 'condition', 'model_id', 'dose', 'optimization_seed'):
            assert r[key] == str(unit[key]), (r['id'], key)
        if r['id'] in raw['unknown']:
            assert r['outcome'] == 'UNKNOWN_OPEN_NO_REPLAY'
            assert all(r[k] == '' for k in ('success', 'controls', 'physics_steps', 'neural_queries', 'native_revision'))
            assert r['trajectory_available'] == 'False' and r['source'] == 'ORIGINAL_UNKNOWN_NO_REPLAY'
            continue
        e = by_id[r['id']]
        assert r['outcome'] == ('SUCCESS' if e['success'] else 'FAILURE')
        assert r['success'] == str(e['success'])
        assert int(r['controls']) == e['steps']
        if r['id'] in originals:
            original = originals[r['id']]
        else:
            source = Path(r['source'])
            assert source.is_relative_to(ROOT), source
            if source.suffix == '.json':
                original = read(source)['row']
            else:
                with tarfile.open(source, 'r:') as archive:
                    original = json.load(archive.extractfile('RESULT.json'))
            historical_sources.append(('ACT historical counter ' + r['id'], source))
        for key, field in (('physics_steps', 'physics_returned'), ('neural_queries', 'query_entered')):
            assert int(r[key]) == original['counters'][field], (r['id'], key)
        assert original['id'] == r['id'] and original['steps'] == e['steps']
        assert original['success'] == e['success'] and original['outcome'] == r['outcome']
        for key in ('root', 'condition', 'model_id', 'dose', 'optimization_seed'):
            assert str(original[key]) == r[key], (r['id'], key)
        assert original['counters']['control_returned'] == int(r['controls'])
        assert r['trajectory_available'] == str(r['id'] in traces)
        assert r['native_revision'] == str(revisions.get(r['id'], ''))
        assert r['source'], r['id']
    assert set(by_id) == {r['id'] for r in result if r['outcome'] in ('SUCCESS', 'FAILURE')}
    assert summary['outcomes'] == dict(SUCCESS=sum(r['success'] for r in rows),
                                      FAILURE=sum(not r['success'] for r in rows))
    missing = {r['id'] for r in rows} - traces.keys()
    assert missing == set(summary['missing_historical_trajectory_ids'])
    for name, group in summary['groups'].items():
        kind, value = name.split(':', 1)
        sub = [r for r in result if (r['condition'] if kind == 'condition' else
               r['model_id'] if kind == 'model' else r['model_id'] + '/' + r['condition']) == value]
        accepted = [r for r in sub if r['outcome'] in ('SUCCESS', 'FAILURE')]
        k = sum(r['outcome'] == 'SUCCESS' for r in accepted)
        assert group == dict(accepted_n=len(accepted), registered_n=len(sub), success=k,
                             failure=len(accepted)-k, invalid_initial=0,
                             unknown_no_replay=len(sub)-len(accepted),
                             descriptive_success_fraction_accepted=k / len(accepted)), name
    exact = {}
    for key in native_costs:
        values = [int(r[key]) for r in result if r['outcome'] in ('SUCCESS', 'FAILURE')]
        assert summary['exact_recorded_costs'][key] == dict(recorded_episodes=len(values),
                                                          recorded_total=sum(values), missing_episode_ids=[])
        exact[key] = sum(values)
    assert exact == dict(controls=249940, physics_steps=12497000, neural_queries=41799)
    assert summary['qualification_queries']['known_cumulative_after_last'] == read(paths[-1])['known_qualification_queries_after'] == 188
    assert summary['experimental_controls'] == {key: contract[key] for key in summary['experimental_controls']}
    audit = summary['audit']
    for key in ('partition', 'outcomes', 'contract_sha256', 'last_accepted', 'confirmatory_statistics_allowed', 'native_spend_since_029'):
        assert audit[key] == summary[key], key
    return dict(final=True, last_accepted=62, registered_n=384, partition=summary['partition'],
                failure=summary['outcomes']['FAILURE'], unknown_no_replay=summary['unknown_no_replay'],
                exact_recorded_costs=exact, native_spend_since_029=native_costs,
                qualification_queries=188, confirmatory_statistics_allowed=False,
                registered_confirmation=summary['registered_confirmation'],
                missing_historical_trajectory_ids=sorted(missing)), [
        *historical_sources,
        ('ACT final results', final / 'ACT_RESULTS.csv'), ('ACT final summary', summary_path),
        ('ACT final report', final / 'ACT_RESULT_REPORT.md'),
        ('ACT 043--054 cloud byte audit', ACT_DIR / 'cloud_first/evidence043_054/ACT_MISSING_LOCAL_CLOUD_AUDIT.json'),
        ('ACT 043--054 cloud audit binding', ACT_DIR / 'cloud_first/evidence043_054/BINDING.json')]


def smol_rows():
    out = {}
    for step in ('0', '250'):
        rows = []
        for path in sorted((SMOL_RUN / 'evaluation' / step).glob('*.json')):
            if path.name.endswith('.GET.json'):
                continue
            d = read(path)
            if 'seed' not in d:
                continue
            rows.append(d)
        out[step] = rows
    return out


def pi0_rows():
    with PI0_CSV.open(encoding='utf8', newline='') as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r['min_dxy_mm'] = 1000 * float(r['min_dxy'])
        r['final_dxy_mm'] = 1000 * float(r['final_dxy'])
        r['final_yaw_deg'] = float(r['final_yaw_deg'])
        r['controls_completed'] = int(r['controls_completed'])
        r['queries'] = int(r['queries'])
    return rows


def old_rows():
    with OLD_CSV.open(encoding='utf8', newline='') as fh:
        return list(csv.DictReader(fh))


def tex(path, body):
    path.write_text(body, encoding='utf8')


LABELS = {
    'teacher': 'DDPM100 teacher',
    'ddim25': 'DDIM25',
    'fte_6101': 'FTE 6101',
    'fte_6102': 'FTE 6102',
    'act_7101': 'Native ACT 7101',
    'act_7102': 'Native ACT 7102',
    'imagenet_frozen_6101': 'ImageNet-frozen 6101',
    'imagenet_frozen_6102': 'ImageNet-frozen 6102',
    'imagenet_finetuned_6101': 'ImageNet-finetuned 6101',
    'imagenet_finetuned_6102': 'ImageNet-finetuned 6102',
    'r3m_6101': 'R3M 6101',
    'r3m_6102': 'R3M 6102',
    'untrained_6101': 'Untrained encoder 6101',
    'untrained_6102': 'Untrained encoder 6102',
    'hold': 'Hold (no motion)',
}


def main(through=None):
    TABLES.mkdir(parents=True, exist_ok=True)
    act_paths = act_acceptances(through)
    act, raw = act_rows(act_paths)
    act_trace, act_trace_sources = act_traces(act, raw, act_paths)
    final_act, final_sources = validate_act_final(act, raw, act_paths, act_trace)
    act_scope = 'final observed outcomes' if final_act else 'accepted prefix'
    smol = smol_rows()
    pi0 = pi0_rows()
    old = old_rows()
    recomp = read(PI0_RECOMP)
    budget = read(SMOL_BUDGET)
    a30_costs = read(ACT_030)['costs_new']
    base, cand = smol['0'], smol['250']
    assert len(base) == len(cand) == 12 and all(r['step'] == 0 for r in base)
    assert all(r['step'] == 250 for r in cand)
    base_by_seed = {r['seed']: r for r in base}
    cand_by_seed = {r['seed']: r for r in cand}
    assert len(base_by_seed) == 12 and base_by_seed.keys() == cand_by_seed.keys()
    pairs = [(base_by_seed[seed], cand_by_seed[seed]) for seed in sorted(base_by_seed)]
    deltas_mm = [1000 * (c['final_distance_m'] - b['final_distance_m']) for b, c in pairs]
    analysis = read(SMOL_ANALYSIS)
    assert analysis['status'] == 'COMPLETE' and analysis['paired_valid_observed'] == 12
    traces = {step: [t for key, t in analysis['traces'].items() if key.startswith(f'{step}:')]
              for step in ('0', '250')}
    stalled = [t['trailing_actions_with_exactly_unchanged_recorded_block_xyz']
               for t in traces['250'] if not t['any_success']]
    assert len(traces['250']) == 12 and len(stalled) == 11

    act_n, act_k = len(act), sum(r['success'] for r in act)
    act_home = [r for r in act if r['condition'] == 'home']
    act_shift = [r for r in act if r['condition'] == 'target_x_p030']
    act_models = {}
    for m in ('24_7101', '24_7102', '96_7101', '96_7102'):
        sub = [r for r in act if r['model'] == m]
        act_models[m] = dict(n=len(sub), k=sum(r['success'] for r in sub))
    smol_base_k = sum(bool(r['success']) for r in base)
    smol_cand_k = sum(bool(r['success']) for r in cand)
    assert all(r['reason'] in ('ENVELOPE_REFUSAL', 'TIMEOUT') for r in pi0)
    pi0_pos = [r for r in pi0 if r['min_dxy_mm'] <= 15.0]
    pi0_home = [r for r in pi0 if r['condition'] == 'home']
    pi0_shift = [r for r in pi0 if r['condition'] == 'target_x_p030']
    smol_cand_final = [r['final_distance_m'] for r in cand]
    smol_base_final = [r['final_distance_m'] for r in base]
    def totals(rows):
        return dict(proposals=sum(r['proposals'] for r in rows), legal=sum(r['legal'] for r in rows),
                    ood=sum(r['ood'] for r in rows),
                    mean_final=sum(r['final_distance_m'] for r in rows) / len(rows))
    base_tot, cand_tot = totals(base), totals(cand)
    promo = read(SMOL_RUN / 'PROMOTION_250.json')
    assert promo['promote'] is False and promo['paired_valid'] == 12
    v0 = read(SMOL_RUN / 'VALIDATION_0.json')
    v250 = read(SMOL_RUN / 'VALIDATION_250.json')
    assert len(v0['rows']) == len(v250['rows']) == 63
    assert [r['index'] for r in v0['rows']] == [r['index'] for r in v250['rows']]

    d = dict(
        act=dict(n=act_n, k=act_k, home_n=len(act_home), home_k=sum(r['success'] for r in act_home),
                 shift_n=len(act_shift), shift_k=sum(r['success'] for r in act_shift),
                 models=act_models,
                 released_units=sum(r['steps'] for r in act),
                 queries_per_full_episode=a30_costs['neural_queries'] // 4),
        act_legacy48=dict(k=sum(e['success'] for e in raw['episodes']), n=len(raw['episodes'])),
        smol=dict(base_n=len(base), base_k=smol_base_k, cand_n=len(cand), cand_k=smol_cand_k,
                  run_root=str(SMOL_RUN),
                  updates=budget['used']['optimizer_updates'],
                  validation_forwards=budget['used']['validation_forwards'],
                  controls=budget['used']['controls'], queries=budget['used']['chunk_queries'],
                  episodes=budget['used']['episodes_committed'],
                  spent_evaluation_s=round(budget['spent_s']['evaluation'], 1),
                  spent_training_s=round(budget['spent_s']['training'], 1),
                  base_final_median_mm=round(1000 * median(smol_base_final), 1),
                  cand_final_median_mm=round(1000 * median(smol_cand_final), 1),
                  paired_median_delta_mm=round(median(deltas_mm), 1),
                  base_only=sum(b['success'] and not c['success'] for b, c in pairs),
                  cand_only=sum(c['success'] and not b['success'] for b, c in pairs),
                  base_min_mm=round(1000 * min(smol_base_final), 1),
                  cand_min_mm=round(1000 * min(smol_cand_final), 1),
                  base_success_seeds=[r['seed'] for r in base if r['success']],
                  cand_success_seeds=[r['seed'] for r in cand if r['success']],
                  cand_success_controls=[r['controls'] for r in cand if r['success']],
                  val_loss_before=round(v0['mean_loss'], 3),
                  val_loss_after=round(v250['mean_loss'], 3),
                  val_rows=len(v0['rows'])),
        pi0=dict(n=len(pi0), k=0, home_n=len(pi0_home), shift_n=len(pi0_shift),
                 refusal=sum(1 for r in pi0 if r['reason'] == 'ENVELOPE_REFUSAL'),
                 timeout=sum(1 for r in pi0 if r['reason'] == 'TIMEOUT'),
                 never_pos=len(pi0) - len(pi0_pos),
                 min_dxy_mm=round(min(r['min_dxy_mm'] for r in pi0), 3),
                 controls=recomp['controls'], queries=recomp['queries'], updates=recomp['updates']),
        old={r['model']: dict(k=int(r['success']), n=int(r['registered']), percent=r['success_percent'])
             for r in old},
    )
    d['act'].update(final_act or dict(final=False, last_accepted=int(act_paths[-1].stem[-3:]),
                                     registered_n=384, confirmatory_statistics_allowed=False))
    d['act_trace'] = dict(n=len(act_trace), position=sum(v[1] for v in act_trace.values()),
                          position_only=sum(act_trace[r['id']][1] and not r['success']
                                            for r in act if r['id'] in act_trace))

    def row(label, protocol, k, n, interval=True):
        if not interval:
            return f'{label} & {protocol} & {k}/{n} & --- ' + r'\\'
        lo, hi = wilson(k, n)
        return f'{label} & {protocol} & {k}/{n} & {pct(lo)}--{pct(hi)} \\\\'

    # Table 1: anchored cross-stratum view
    lines = [r'\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{4pt}',
             r'\caption{Success on each protocol, with the retained lightweight anchors repeated for orientation. '
             r'ACT 384-contract rows are descriptive only: two original UNKNOWNs prevent registered confirmation; no ACT interval is computed. '
             r'Other protocol intervals are pointwise Wilson 95\% intervals for the fixed episode set; they are not population or '
             r'spatial-generalization intervals. Rows are never pooled across protocols.}'
             r'\label{tab:success}',
             r'\begin{tabular}{llrr}\toprule',
             r'Policy instance & Protocol & Success & Wilson 95\% (percent)\\ \midrule']
    for key in ('teacher', 'ddim25', 'fte_6101', 'act_7101'):
        r = d['old'][key]
        lines.append(row(LABELS[key], 'Retained 100 home states', r['k'], r['n']))
    lines.append(r'\midrule')
    lines.append(row('ACT 384-contract (4 checkpoints)', f'384 registered, {act_scope}', act_k, act_n, interval=False))
    lines.append(row('~~~~ home condition', 'Frozen contract', d['act']['home_k'], d['act']['home_n'], interval=False))
    lines.append(row('~~~~ target X$+$30 mm', 'Frozen contract', d['act']['shift_k'], d['act']['shift_n'], interval=False))
    lines.append(r'\midrule')
    lines.append(row('SmolVLA base', 'Paired pilot', smol_base_k, len(base)))
    lines.append(row('SmolVLA after 250 updates', 'Paired pilot', smol_cand_k, len(cand)))
    lines.append(r'\midrule')
    lines.append(row('$\pi_0$ after 5000 updates', 'Final evaluation, home $+$ shifted', 0, len(pi0)))
    lines.append(row('~~~~ home condition', 'Final evaluation', 0, len(pi0_home)))
    lines.append(row('~~~~ target X$+$30 mm', 'Final evaluation', 0, len(pi0_shift)))
    lines += [r'\bottomrule\end{tabular}\end{table}', '']
    tex(TABLES / 'success.tex', '\n'.join(lines))

    # Table 2: full retained 100-state comparison
    lines = [r'\begin{table}[htbp]\centering\small',
             r'\caption{All retained instances on the shared 100 home states (September 2026 evidence, recomputed from '
             r'\texttt{BEHAVIOR\_COMPARISON.csv}). These rows are paired by reset key within the pool but are not an '
             r'independent replication. The three new families in this paper were not evaluated on these keys.}'
             r'\label{tab:retained}',
             r'\begin{tabular}{lrr}\toprule',
             r'Retained instance & Success & Wilson 95\% (percent)\\ \midrule']
    order = ['teacher', 'ddim25', 'fte_6101', 'fte_6102', 'act_7101', 'act_7102',
             'imagenet_frozen_6101', 'imagenet_frozen_6102', 'imagenet_finetuned_6101',
             'imagenet_finetuned_6102', 'r3m_6101', 'r3m_6102', 'untrained_6101',
             'untrained_6102', 'hold']
    for key in order:
        r = d['old'][key]
        lo, hi = wilson(r['k'], r['n'])
        lines.append(f'{LABELS[key]} & {r["k"]}/{r["n"]} & {pct(lo)}--{pct(hi)} \\\\')
    lines += [r'\bottomrule\end{tabular}\end{table}', '']
    tex(TABLES / 'retained.tex', '\n'.join(lines))

    # Table 3: ACT by checkpoint
    lines = [r'\begin{table}[htbp]\centering\small',
             r'\caption{Accepted units of the frozen 384-unit ACT contract by checkpoint (training-episode dose $\times$ '
             r'optimization seed). The contract target is 48 roots per condition per checkpoint; '
             r'two original UNKNOWNs remain outside the observed denominators.}'
             r'\label{tab:act}',
             r'\begin{tabular}{lrrrr}\toprule',
             r'Checkpoint & Dose & Seed & Success & Accepted units\\ \midrule']
    for m in ('24_7101', '24_7102', '96_7101', '96_7102'):
        dose, seed = m.split('_')
        v = act_models[m]
        label = m.replace('_', r'\_')
        lines.append(f'{label} & {dose} & {seed} & {v["k"]}/{v["n"]} & {v["n"]}/96 \\\\')
    lines += [r'\bottomrule\end{tabular}\end{table}', '']
    tex(TABLES / 'act.tex', '\n'.join(lines))

    # Table 4: failure geometry
    lines = [r'\begin{table}[htbp]\centering\small',
             r'\caption{Failure geometry reported by each stratum. Reach means any recorded state within 15\,mm of the '
             r'target; the task additionally requires yaw $\leq 5^\circ$ at the same state. A dash means the stratum does '
             r'not expose that statistic; it is missing evidence, not a zero.}'
             r'\label{tab:near}',
             r'\begin{tabular}{llrrr}\toprule',
             r'Stratum & Unit group & Traces & Position reach & Min distance (mm)\\ \midrule']
    for m in ('24_7101', '24_7102', '96_7101', '96_7102'):
        observed = [act_trace[r['id']] for r in act if r['model'] == m and r['id'] in act_trace]
        reaches = sum(reached for _, reached in observed)
        distance = 1000 * median(dxy for dxy, _ in observed)
        label = m.replace('_', r'\_')
        lines.append(f'ACT {act_scope} & {label} & {len(observed)}/{act_models[m]["n"]} & '
                     f'{reaches} & {distance:.1f} (median) \\\\')
    lines.append(r'\midrule')
    for step, label in (('0', 'SmolVLA base'), ('250', 'SmolVLA 250-update')):
        distances = [t['minimum_observed_distance_m'] for t in traces[step]]
        lines.append(f'{label} & 12 paired states & {len(distances)}/12 & '
                     f'{sum(x <= .015 for x in distances)} & {1000 * min(distances):.3f} (minimum) \\\\')
    lines.append(r'\midrule')
    lines.append(f'$\pi_0$ 5000 updates & 12 final episodes & {len(pi0)} & {len(pi0_pos)} & {d["pi0"]["min_dxy_mm"]:.3f} (minimum) \\\\')
    lines += [r'\bottomrule\end{tabular}\end{table}', '']
    tex(TABLES / 'near_miss.tex', '\n'.join(lines))

    # Table 5: cost
    act_query_label = (str(final_act['exact_recorded_costs']['neural_queries']) + ' total'
                       if final_act else str(d['act']['queries_per_full_episode']) + ' per full episode')
    lines = [r'\begin{table}[htbp]\centering\small',
             r'\caption{Recorded training and inference exposure. These are project-specific measurements, not '
             r'matched-budget comparisons: the retained instances and the three new families were produced under '
             r'different contracts, data and hardware. ACT formal queries exclude separately recorded qualification queries.}'
             r'\label{tab:cost}',
             r'\begin{tabular}{llrr}\toprule',
             r'Family & Recorded endpoint & Controls & Policy queries\\ \midrule',
             r'Retained comparison & 15 fixed instances & 100 episodes each & not recorded \\',
             f'ACT 384-contract & 4 checkpoints at step 5000 & {d["act"]["released_units"]} & {act_query_label} \\\\',
             f'SmolVLA pilot & {d["smol"]["updates"]} optimizer updates & {d["smol"]["controls"]} & {d["smol"]["queries"]} \\\\',
             f'$\pi_0$ & {d["pi0"]["updates"]} optimizer updates & {d["pi0"]["controls"]} & {d["pi0"]["queries"]} \\\\',
             r'\bottomrule\end{tabular}\end{table}', '']
    tex(TABLES / 'cost.tex', '\n'.join(lines))

    from identity_table import build_identity
    d['smol_totals'] = dict(base=base_tot, cand=cand_tot)
    d['smol_promotion'] = {k: promo[k] for k in ('promote','net_success_gain','paired_valid','distance_improved_10mm','block_moved_10mm','legal_rate')}
    d['identity'] = build_identity(read, SMOL_RUN / 'checkpoints' / 'LATEST.json', tex, TABLES, ACT_CONTRACT, PI0_INDEX)

    a_models = act_models
    def ck(m):
        v = a_models[m]
        return f'{v["k"]}/{v["n"]}'
    macro = {
        'ActK': act_k, 'ActN': act_n, 'ActPct': f'{100 * act_k / act_n:.1f}',
        'ActRegistered': 384, 'ActUnknown': 2, 'ActFailure': act_n - act_k,
        **{f'ActShift{label}{stat}': sum((r['success'] if stat == 'K' else 1) for r in act_shift
                                      if r['model'].startswith(dose + '_'))
           for label, dose in (('Low', '24'), ('High', '96')) for stat in ('K', 'N')},
        'ActHomeK': d['act']['home_k'], 'ActHomeN': d['act']['home_n'],
        'ActShiftK': d['act']['shift_k'], 'ActShiftN': d['act']['shift_n'],
        'ActUnexecuted': 384 - 2 - act_n, 'ActControls': f'{d["act"]["released_units"]:,}',
        'ActCkA': ck('24_7101'), 'ActCkB': ck('24_7102'), 'ActCkC': ck('96_7101'), 'ActCkD': ck('96_7102'),
        'ActTraceN': d['act_trace']['n'], 'ActTraceReach': d['act_trace']['position'],
        'ActTraceReachFail': d['act_trace']['position_only'],
        'SmolBaseK': smol_base_k, 'SmolBaseN': len(base),
        'SmolCandK': smol_cand_k, 'SmolCandN': len(cand), 'SmolRemaining': 12 - len(cand),
        'SmolMedianBase': f'{d["smol"]["base_final_median_mm"]:.1f}',
        'SmolMedianCand': f'{d["smol"]["cand_final_median_mm"]:.1f}',
        'SmolPairMedianDelta': f'{d["smol"]["paired_median_delta_mm"]:+.1f}',
        'SmolBaseOnly': d['smol']['base_only'], 'SmolCandOnly': d['smol']['cand_only'],
        'SmolStallLo': min(stalled), 'SmolStallHi': max(stalled),
        'SmolMinBase': f'{d["smol"]["base_min_mm"]:.1f}',
        'SmolMinCand': f'{d["smol"]["cand_min_mm"]:.1f}',
        'SmolControls': f'{d["smol"]["controls"]:,}', 'SmolQueries': f'{d["smol"]["queries"]:,}',
        'SmolEpisodes': d['smol']['episodes'], 'SmolEvalS': f'{d["smol"]["spent_evaluation_s"]:,.1f}',
        'SmolUpdates': d['smol']['updates'], 'SmolValFwd': d['smol']['validation_forwards'],
        'SmolBaseLegal': f'{base_tot["legal"]:,}', 'SmolBaseProposals': f'{base_tot["proposals"]:,}',
        'SmolBaseOod': f'{base_tot["ood"]:,}', 'SmolCandLegal': f'{cand_tot["legal"]:,}',
        'SmolCandProposals': f'{cand_tot["proposals"]:,}', 'SmolCandOod': f'{cand_tot["ood"]:,}',
        'SmolBaseMeanFinal': f'{base_tot["mean_final"]:.4f}', 'SmolCandMeanFinal': f'{cand_tot["mean_final"]:.4f}',
        'SmolNetGain': promo['net_success_gain'], 'SmolDistImproved': promo['distance_improved_10mm'],
        'SmolBlockMoved': promo['block_moved_10mm'], 'SmolLegalRate': f'{promo["legal_rate"]:.1f}',
        'PiZeroN': d['pi0']['n'], 'PiZeroRefusal': d['pi0']['refusal'], 'PiZeroTimeout': d['pi0']['timeout'],
        'PiZeroNever': d['pi0']['never_pos'], 'PiZeroMin': f'{d["pi0"]["min_dxy_mm"]:.3f}',
        'PiZeroControls': f'{d["pi0"]["controls"]:,}', 'PiZeroQueries': f'{d["pi0"]["queries"]:,}',
        'PiZeroUpdates': f'{d["pi0"]["updates"]:,}',
    }
    if final_act:
        macro.update(ActPhysics=f'{final_act["exact_recorded_costs"]["physics_steps"]:,}',
                     ActQueries=f'{final_act["exact_recorded_costs"]["neural_queries"]:,}',
                     ActQualificationQueries=final_act['qualification_queries'])
    body = ''.join(r'\newcommand{\%s}{%s}' % (k, v) + '\n' for k, v in macro.items())
    (TABLES / 'numbers.tex').write_text(body, encoding='utf8')

    # Table 6: source provenance
    sources = [
        ('ACT output contract', ROOT / 'plans/pusht_formal_act_20261022/OUTPUT_CONTRACT.json'),
        ('ACT training pool', ROOT / 'deliverables/pusht_dataset192_20261022/manifest.json'),
        ('ACT 48-unit rehash', ACT_RAW),
        *final_sources,
        ('ACT 029 batch', ACT_029),
        *[item for item in act_trace_sources if item[1] != ACT_029],
        *((f'ACT {path.stem[-3:]} batch', path) for path in act_paths),
        ('SmolVLA terminal acceptance', SMOL_ACCEPT),
        ('SmolVLA paired analysis', SMOL_ANALYSIS),
        ('SmolVLA promotion', SMOL_RUN / 'PROMOTION_250.json'),
        ('SmolVLA budget snapshot', SMOL_BUDGET),
        ('SmolVLA validation step 0', SMOL_RUN / 'VALIDATION_0.json'),
        ('SmolVLA validation step 250', SMOL_RUN / 'VALIDATION_250.json'),
        ('SmolVLA base evaluations', SMOL_RUN / 'evaluation' / '0'),
        ('SmolVLA candidate evaluations', SMOL_RUN / 'evaluation' / '250'),
        ('pi0 final behavior', PI0_CSV),
        ('pi0 recomputation', PI0_RECOMP),
        ('Retained 100-state comparison', OLD_CSV),
    ]
    lines = [r'\begin{table}[htbp]\centering\small',
             r'\caption{Evidence consumed by \texttt{make\_tables.py}. ACT series digests bind the ordered '
             r'labels and full file digests in \texttt{derived.json}. Directory digests bind the episode JSON files.}'
             r'\label{tab:provenance}',
             r'\begin{tabular}{llr}\toprule',
             r'Stratum & File & SHA-256 (first 16)\\ \midrule']
    prov, series = {}, {}
    for label, path in sources:
        path = Path(path)
        if path.is_dir():
            h = hashlib.sha256()
            episode_files = []
            for f in sorted(path.glob('*.json')):
                if f.name.endswith('.GET.json'):
                    continue
                raw = f.read_bytes()
                if b'"seed"' not in raw:
                    continue
                episode_files.append(f)
                h.update(f.name.encode())
                h.update(raw)
            digest = h.hexdigest()
            shown = f'{len(episode_files)} episode JSON files'
        else:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            shown = path.name
            shown = r'\texttt{' + shown.replace('_', r'\_') + '}'
        prov[label] = dict(path=str(path), sha256=digest)
        group = act_source_group(label)
        if group is not None:
            series.setdefault(group, []).append((label, digest))
            continue
        lines.append(f'{label} & {shown} & \\texttt{{{digest[:16]}}} \\\\')
        if label == 'ACT 029 batch':
            series_start = len(lines)
    lines[series_start:series_start] = [
        f'{label} & {len(entries)} files & \\texttt{{{provenance_series_digest(entries)[:16]}}} \\\\'
        for label, entries in series.items()
    ]
    lines += [r'\bottomrule\end{tabular}\end{table}', '']
    tex(TABLES / 'provenance.tex', '\n'.join(lines))
    d['provenance'] = prov

    (HERE / 'derived.json').write_text(json.dumps(d, indent=2) + '\n', encoding='utf8')
    print(json.dumps({k: v for k, v in d.items() if k != 'old'}, indent=1))
    print('old keys:', len(d['old']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--act-through', type=int, help='last accepted ACT revision for this snapshot')
    main(parser.parse_args().act_through)
