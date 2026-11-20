"""Re-derive every quoted number and reject the manuscript on any disagreement.

Reconstructs counts from evidence independently of generated tables, shares the
source-discovery/final-reconciliation helpers, and checks manuscript bindings.
"""
import csv
import ast
import re
import hashlib
import json
import sys
from pathlib import Path
from statistics import median

from make_tables import act_acceptances, act_source_group, act_traces, provenance_series_digest, validate_act_final

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
MS = (HERE / 'manuscript.tex').read_text(encoding='utf8')
TABLES = '\n'.join(p.read_text(encoding='utf8') for p in sorted((HERE / 'tables').glob('*.tex')))
CORPUS = (MS + '\n' + TABLES).replace('{,}', ',')


def read(p):
    return json.loads(Path(p).read_text(encoding='utf8'))


def texnum(v):
    """Format a number the way LaTeX sources it (thousands in {,})."""
    s = f'{v:,}'
    return s


def check(name, needle, corpus=CORPUS):
    ok = needle in corpus
    print(('PASS ' if ok else 'FAIL ') + name + ' :: ' + needle)
    return ok


def main():
    ok = True
    derived = read(HERE / 'derived.json')
    provenance = derived['provenance']
    batch_paths = {Path(item['path']) for label, item in provenance.items()
                   if act_source_group(label) == 'ACT native batch receipts'}
    trace_paths = {Path(item['path']) for label, item in provenance.items()
                   if act_source_group(label) == 'ACT trace rehashes' or label == 'ACT 029 batch'}
    # ---- ACT ----
    raw = read(ROOT / 'reports/three_lines_completion_20261104/act/RAW48_ANALYSIS.json')
    rows = [dict(id=e['id'], model=e['model'], condition=e['condition'], success=bool(e['success']),
                 steps=e['steps']) for e in raw['episodes']]
    for r in read(ROOT / 'reports/three_lines_completion_20261104/act/continuation003/SCIENCE029.json')['new_results']:
        rows.append(dict(id=r['id'], model=r['id'].split('/')[2], condition=r['id'].split('/')[1],
                         success=bool(r['success']), steps=r['controls']))
    act_paths = act_acceptances(max(int(p.stem[-3:]) for p in batch_paths))
    assert set(act_paths) == batch_paths
    for path in act_paths:
        for c in read(path)['native_commits']:
            r = c['row']
            rows.append(dict(id=r['id'], model=r['model_id'], condition=r['condition'],
                             success=bool(r['success']), steps=r['steps']))
    assert len(rows) == len({r['id'] for r in rows}) == read(act_paths[-1])['formal_partition_after']['accepted']
    k = sum(r['success'] for r in rows)
    home = [r for r in rows if r['condition'] == 'home']
    shift = [r for r in rows if r['condition'] == 'target_x_p030']
    ok &= check('ACT total', f'{k}/{len(rows)}')
    ok &= check('ACT home', f'{sum(r["success"] for r in home)}/{len(home)}')
    ok &= check('ACT shifted', f'{sum(r["success"] for r in shift)}/{len(shift)}')
    for m in ('24_7101', '24_7102', '96_7101', '96_7102'):
        sub = [r for r in rows if r['model'] == m]
        ok &= check(f'ACT {m}', f'{sum(r["success"] for r in sub)}/{len(sub)}')
    ok &= check('ACT 48 rehash', f'{sum(e["success"] for e in raw["episodes"])}/48')
    traces, trace_sources = act_traces(rows, raw, act_paths, trace_paths)
    assert {path for _, path in trace_sources} == trace_paths
    reached = {unit for unit, (_, hit) in traces.items() if hit}
    reached_failure = sum(r['id'] in reached and not r['success'] for r in rows)
    for name, value in (('ActTraceN', len(traces)), ('ActTraceReach', len(reached)),
                        ('ActTraceReachFail', reached_failure)):
        ok &= check(name, fr'\newcommand{{\{name}}}{{{value}}}')
    exemplar = read(act_paths[0].parents[1] / 'continuation005/SCIENCE031.json')['new_results']
    low, high = exemplar[2:]
    assert low['id'] == '2036103207/target_x_p030/24_7101' and not low['success']
    assert high['id'] == '2036103207/target_x_p030/96_7101' and high['success']
    ok &= check('ACT matched shifted example', fr'{high["controls"]} controls, reaching {high["final_dxy_mm"]:.1f}\,mm')
    ok &= check('ACT low-dose position at timeout', fr'{low["final_dxy_mm"]:.1f}\,mm from the goal')
    controls = sum(r['steps'] for r in rows)
    ok &= check('ACT released controls', texnum(controls))
    assert derived['act']['queries_per_full_episode'] == 167
    final_act, final_sources = validate_act_final(rows, raw, act_paths, traces)
    # Bind derived fields to a fresh independent evidence reconstruction.
    act_derived = derived['act']
    expected_counts = dict(n=len(rows), k=k, home_n=len(home), home_k=sum(r['success'] for r in home),
                           shift_n=len(shift), shift_k=sum(r['success'] for r in shift), released_units=controls)
    for key, value in expected_counts.items():
        assert act_derived[key] == value, key
    assert derived['act_trace'] == dict(n=len(traces), position=len(reached), position_only=reached_failure)
    for m in ('24_7101', '24_7102', '96_7101', '96_7102'):
        sub = [r for r in rows if r['model'] == m]
        assert act_derived['models'][m] == dict(k=sum(r['success'] for r in sub), n=len(sub))
    macros = dict(ActK=k, ActN=len(rows), ActRegistered=384, ActUnknown=2,
                  ActFailure=len(rows)-k, ActUnexecuted=382-len(rows), ActControls=f'{controls:,}')
    for label, dose in (('Low', '24'), ('High', '96')):
        sub = [r for r in shift if r['model'].startswith(dose + '_')]
        macros['ActShift' + label + 'K'] = sum(r['success'] for r in sub)
        macros['ActShift' + label + 'N'] = len(sub)
    if final_act:
        for key, value in final_act.items():
            assert act_derived[key] == value, key
        for label, path in final_sources:
            assert provenance[label]['path'] == str(path), label
        macros.update(ActPhysics=f'{final_act["exact_recorded_costs"]["physics_steps"]:,}',
                      ActQueries=f'{final_act["exact_recorded_costs"]["neural_queries"]:,}',
                      ActQualificationQueries=final_act['qualification_queries'])
        assert 'accepted prefix' not in MS.lower()
        assert 'accepted prefix' not in TABLES.lower()
        ok &= check('final ACT README registered scope', '384', (HERE / 'README.md').read_text(encoding='utf8'))
    for name, value in macros.items():
        ok &= check(name, fr'\newcommand{{\{name}}}{{{value}}}')
    assert not re.search(r'\\Act(?:Lo|Hi)\b', CORPUS), 'ACT intervals are not permitted'
    # Every ACT-contract line in the interval column must explicitly omit it.
    success_table = (HERE / 'tables/success.tex').read_text(encoding='utf8')
    act_lines = [line for line in success_table.splitlines()
                 if (line.startswith('ACT 384-contract') or ' & Frozen contract & ' in line)]
    assert len(act_lines) == 3 and all('& --- ' in line for line in act_lines)
    # Verify that the ACT figure panel disables interval computation as well as display.
    figure_tree = ast.parse((HERE / 'make_figure.py').read_text(encoding='utf8'))
    act_panels = [node for node in ast.walk(figure_tree) if isinstance(node, ast.Call)
                  and isinstance(node.func, ast.Name) and node.func.id == 'panel'
                  and len(node.args) >= 4 and isinstance(node.args[3], ast.Constant)
                  and node.args[3].value == '#1f77b4']
    assert len(act_panels) == 1
    assert any(kw.arg == 'interval' and isinstance(kw.value, ast.Constant) and kw.value.value is False
               for kw in act_panels[0].keywords), 'ACT figure interval must be disabled'


    # ---- SmolVLA ----
    run = Path(derived['smol']['run_root'])
    assert run.is_dir()
    def episodes(step):
        out = []
        for p in sorted((run / 'evaluation' / step).glob('*.json')):
            if p.name.endswith('.GET.json'):
                continue
            d = read(p)
            if 'seed' in d:
                out.append(d)
        return out
    base, cand = episodes('0'), episodes('250')
    budget = read(run / 'BUDGET.json')
    assert len(base) == 12 and len(cand) == budget['used']['episodes_committed'] - 12
    ok &= check('Smol base', f'{sum(bool(r["success"]) for r in base)}/{len(base)}')
    ok &= check('Smol cand', f'{sum(bool(r["success"]) for r in cand)}/{len(cand)}')
    ok &= check('Smol updates', str(budget['used']['optimizer_updates']))
    ok &= check('Smol validation', str(budget['used']['validation_forwards']))
    ok &= check('Smol controls', texnum(budget['used']['controls']))
    ok &= check('Smol queries', texnum(budget['used']['chunk_queries']))
    ok &= check('Smol eval seconds', f'{budget["spent_s"]["evaluation"]:,.1f}')
    ok &= check('Smol train seconds', f'{budget["spent_s"]["training"]:.1f}')
    ok &= check('Smol base median mm', f'{1000*median(r["final_distance_m"] for r in base):.1f}')
    ok &= check('Smol cand median mm', f'{1000*median(r["final_distance_m"] for r in cand):.1f}')
    smol_final = ROOT / 'reports/three_lines_completion_20261104/smol/final_analysis003/final_pilot_result001'
    with (smol_final / 'PAIRED_OUTCOMES.csv').open(encoding='utf8', newline='') as fh:
        pairs = list(csv.DictReader(fh))
    assert len(pairs) == 12 and all(r['paired_valid'] == 'True' for r in pairs)
    assert sum(r['base_success'] != r['candidate_success'] for r in pairs) == 2
    delta = -1000 * median(float(r['distance_gain_m']) for r in pairs)
    ok &= check('Smol paired median delta mm', fr'\newcommand{{\SmolPairMedianDelta}}{{{delta:+.1f}}}')
    succ_seed = [r['seed'] for r in cand if r['success']]
    assert succ_seed == [18103003]
    ok &= check('Smol cand success seed', str(18103003))
    v0, v250 = read(run / 'VALIDATION_0.json'), read(run / 'VALIDATION_250.json')
    assert len(v0['rows']) == len(v250['rows']) == 63
    ok &= check('Smol validation loss step 0', f'{v0["mean_loss"]:.3f}')
    ok &= check('Smol validation loss step 250', f'{v250["mean_loss"]:.3f}')

    # ---- pi0 ----
    with (ROOT / 'reports/three_lines_completion_20261104/pi0/FINAL_BEHAVIOR.csv').open(encoding='utf8', newline='') as fh:
        p0 = list(csv.DictReader(fh))
    rec = read(ROOT / 'reports/three_lines_completion_20261104/pi0/LOCAL_RECOMPUTATION.json')
    assert len(p0) == 12 and all(r['reason'] in ('ENVELOPE_REFUSAL', 'TIMEOUT') for r in p0)
    ok &= check('pi0 success', f'0/{len(p0)}')
    ok &= check('pi0 home', f'0/{sum(1 for r in p0 if r["condition"]=="home")}')
    ok &= check('pi0 shifted', f'0/{sum(1 for r in p0 if r["condition"]!="home")}')
    ok &= check('pi0 refusals', str(sum(1 for r in p0 if r['reason'] == 'ENVELOPE_REFUSAL')))
    ok &= check('pi0 timeouts', str(sum(1 for r in p0 if r['reason'] == 'TIMEOUT')))
    ok &= check('pi0 controls', texnum(rec['controls']))
    ok &= check('pi0 queries', texnum(rec['queries']))
    ok &= check('pi0 updates', texnum(rec['updates']))
    near = [r for r in p0 if 1000 * float(r['min_dxy']) <= 15.0]
    assert len(near) == 1
    ok &= check('pi0 never within 15mm', str(len(p0) - len(near)))
    ok &= check('pi0 min dxy', '8.648')
    row = next(r for r in p0 if r['min_dxy'] == min(x['min_dxy'] for x in p0))
    assert row['episode_id'] == '2036306005:target_x_p030'

    idn = derived['identity']
    tot = derived['smol_totals']
    ok &= check('Smol base legal', f"{tot['base']['legal']:,}")
    ok &= check('Smol base proposals', f"{tot['base']['proposals']:,}")
    ok &= check('Smol base ood', f"{tot['base']['ood']:,}")
    ok &= check('Smol cand legal', f"{tot['cand']['legal']:,}")
    ok &= check('Smol cand proposals', f"{tot['cand']['proposals']:,}")
    ok &= check('Smol cand ood', f"{tot['cand']['ood']:,}")
    ok &= check('Smol base mean final', f"{tot['base']['mean_final']:.4f}")
    ok &= check('Smol cand mean final', f"{tot['cand']['mean_final']:.4f}")
    ok &= check('identity ACT bytes', f"{idn['act_bytes'][0]:,}")
    ok &= check('identity ACT max bytes', f"{idn['act_bytes'][-1]:,}")
    ok &= check('identity Smol bytes', f"{idn['smol_bytes']:,}")
    ok &= check('identity pi0 bytes', f"{idn['pi0_bytes']:,}")

    promo = derived['smol_promotion']
    assert promo['promote'] is False
    ok &= check('promo net gain', str(promo['net_success_gain']))
    ok &= check('promo distance improved', str(promo['distance_improved_10mm']))
    ok &= check('promo blocks moved', str(promo['block_moved_10mm']))
    ok &= check('promo legal rate', f"{promo['legal_rate']:.1f}")

    readme = (HERE / 'README.md').read_text(encoding='utf8')
    ok &= check('README ACT', f'{k}/{len(rows)}', readme)
    ok &= check('README Smol candidate', f'{sum(bool(r["success"]) for r in cand)}/{len(cand)}', readme)

    # ---- retained ----
    with (ROOT / 'reports/20261019_l1_envelope_paper_closeout_v1/BEHAVIOR_COMPARISON.csv').open(encoding='utf8', newline='') as fh:
        old = {r['model']: r for r in csv.DictReader(fh)}
    for key in ('ddim25', 'teacher', 'fte_6101', 'fte_6102', 'act_7101', 'act_7102'):
        ok &= check(f'retained {key}', f'{old[key]["success"]}/100')

    # ---- provenance freshness ----
    series = {}
    for label, item in provenance.items():
        p = Path(item['path'])
        if p.is_dir():
            h = hashlib.sha256()
            for f in sorted(p.glob('*.json')):
                if f.name.endswith('.GET.json'):
                    continue
                raw = f.read_bytes()
                if b'"seed"' not in raw:
                    continue
                h.update(f.name.encode())
                h.update(raw)
            actual = h.hexdigest()
        else:
            actual = hashlib.sha256(p.read_bytes()).hexdigest()
        same = actual == item['sha256']
        print(('PASS ' if same else 'FAIL ') + 'provenance ' + label)
        ok &= same
        group = act_source_group(label)
        if group is not None:
            series.setdefault(group, []).append((label, actual))
    for label, entries in series.items():
        shown = f'{label} & {len(entries)} files & \\texttt{{{provenance_series_digest(entries)[:16]}}}'
        same = shown in TABLES
        print(('PASS ' if same else 'FAIL ') + 'printed provenance ' + label)
        ok &= same

    # stale snapshots must not survive a regeneration
    stale = ['five accepted candidate', '152.7', '15,044', '2,513', '4,326.0', '17 episodes',
             'five completed candidate seeds', '5 candidate accepted', 'frontier of five', 'frontier of seven', 'frontier of eight', '5 of 12 planned', '1/6 ', 'frontier of six', 'six completed candidate', 'seven accepted candidate', '16,044', '2,680', '4,741.3', '18 episodes', '6 candidate accepted', '6 of 12 planned', '6 of 12 episodes', 'accepted so far']
    for s in stale:
        if s in CORPUS:
            print('FAIL stale string :: ' + s)
            ok = False

    print('VERDICT', 'PASS' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
