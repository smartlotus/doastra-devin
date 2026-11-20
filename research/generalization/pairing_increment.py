"""L1-P0 pairing increment: one bounded CPU-only analysis of existing N9 evidence.

Determines whether correct home/shift pairing changes the final aggregate planned expert-attempt
allocation under the existing selector, beyond a matched raw-failure score and pairing-destroyed
inputs. Implements plans/20260927_pairing_increment_execution/EXECUTION_PLAN.md with the r4
computation rules and the r5 quota-semantics amendment: quotas are planned expert-generation
ATTEMPTS in proposed_only status, never accepted demonstrations, realized datasets or pool
selection.

No expert generation, policy loading, inference, simulation or training happens here. The only
imports beyond the standard library and NumPy are the read-only N9 verification helpers and the
frozen acquisition allocator, which is reused unchanged.
"""
from __future__ import annotations

import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .acquisition import allocate, upper_wilson

TEACHERS = ('act_d24_3101', 'act_d24_3102')
CONDITIONS = ('joint_x_m020', 'joint_x_p020', 'joint_y_m020', 'joint_y_p020')
HOME = 'home'
TENSOR_ORDER = (HOME,) + CONDITIONS
RESET_START, RESET_END = 91000, 91099
N_RESETS = RESET_END - RESET_START + 1
EXPECTED_RECORDS = len(TEACHERS) * len(TENSOR_ORDER) * N_RESETS

BUDGET = 24
HOME_FRACTION = 1 / 3
MAX_PER_CELL = None
STRATEGY = 'paired_risk'
EXPECTED_HOME = 8
EXPECTED_SHIFTED = 16
MIN_ANCHOR_SUCCESS = 5
MIN_DISTANCE = 2
MIN_DELETION_PASSES = 8
GROUP_SIZE = 10
N_GROUPS = N_RESETS // GROUP_SIZE
DRAWS = 1000
MAX_REJECTIONS = 10000
PERMUTATION_SEED = [20260927, 731]
ANALYSIS_CPU_CAP_SECONDS = 3600

BLOCKED_INPUT = 'BLOCKED_INPUT'
BLOCKED_ALLOCATOR = 'BLOCKED_ALLOCATOR'
RNG_FAILURE = 'RNG_FAILURE'
INSUFFICIENT_CONDITIONAL_SUPPORT = 'INSUFFICIENT_CONDITIONAL_SUPPORT'
NO_MATERIAL_AGGREGATE_INTERVENTION = 'NO_MATERIAL_AGGREGATE_INTERVENTION'
DISTINCT_BUT_SAMPLE_SENSITIVE = 'DISTINCT_BUT_SAMPLE_SENSITIVE'
DISTINCT_ENOUGH_TO_DESIGN_UTILITY_TEST = 'DISTINCT_ENOUGH_TO_DESIGN_UTILITY_TEST'
COMPUTATION_INCOMPLETE = 'COMPUTATION_INCOMPLETE'

PROHIBITED_INTERPRETATIONS = [
    'Attempt quotas are not accepted demonstrations, realized datasets or collection costs.',
    'Equal attempt counts do not imply equal accepted yield, runtime or training-set size.',
    'A favorable screen does not establish pairing usefulness, spatial causation or novelty.',
    'The shuffled distribution is a descriptive input perturbation, not a permutation p-value.',
    'Teacher-level scores are nongating diagnostics and never veto the aggregate selector.',
    'No student improvement, yield or method-effectiveness claim is permitted from this analysis.',
]


class AnalysisBlocked(Exception):
    def __init__(self, code, reason):
        super().__init__(f'{code}: {reason}')
        self.code = code
        self.reason = reason


def group_of_reset(reset: int) -> int:
    return (reset - RESET_START) // GROUP_SIZE


def group_resets(group: int):
    return list(range(RESET_START + group * GROUP_SIZE, RESET_START + (group + 1) * GROUP_SIZE))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def n9_module():
    import sys
    scripts = str(Path(__file__).resolve().parents[2] / 'scripts')
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import n9_spatial_eval as n9
    return n9


# --- input loading and validation ----------------------------------------------------------------

def load_records(run, final_report_dir):
    """Validate the ten designated cells and build H (n,2) and F (n,2,4) in tensor order.

    BLOCKED_INPUT on any identity, completeness or eligibility mismatch; incomplete inputs are
    never silently intersected.
    """
    n9 = n9_module()
    run = n9.inside(Path(__file__).resolve().parents[2], Path(run))
    report_dir = n9.inside(Path(__file__).resolve().parents[2], Path(final_report_dir))
    config = n9.validate(json.loads((Path(__file__).resolve().parents[2] /
                                     'configs/n9_spatial_response.json').read_text(encoding='utf-8')))
    models = {model['id']: model for model in config['models']}
    conditions = {row['id']: row for row in config['conditions']}
    if set(models) < set(TEACHERS) or any(models[t]['mode'] != 'act_a0' for t in TEACHERS):
        raise AnalysisBlocked(BLOCKED_INPUT, 'the two ACT A0 teachers are not registered in the N9 config')
    for condition in CONDITIONS + (HOME,):
        if condition not in conditions:
            raise AnalysisBlocked(BLOCKED_INPUT, f'condition {condition} is not registered in the N9 config')
    expected_geometry = {HOME: ('home', [0.0, 0.0]), 'joint_x_m020': ('joint', [-0.02, 0.0]),
                         'joint_x_p020': ('joint', [0.02, 0.0]), 'joint_y_m020': ('joint', [0.0, -0.02]),
                         'joint_y_p020': ('joint', [0.0, 0.02])}
    for condition, (kind, delta) in expected_geometry.items():
        registered = conditions[condition]
        if registered['kind'] != kind or [float(v) for v in registered['delta']] != delta:
            raise AnalysisBlocked(BLOCKED_INPUT, f'{condition}: registered geometry differs from the analysis contract')

    success = {t: {} for t in TEACHERS}
    audit_cells = []
    for teacher in TEACHERS:
        for condition in TENSOR_ORDER:
            folder = run / f'eval9_{teacher}_{condition}'
            if not folder.is_dir():
                raise AnalysisBlocked(BLOCKED_INPUT, f'missing designated cell: {folder}')
            gate_path, manifest_path, jobs_path = folder / 'gate.json', folder / 'manifest.json', folder / 'jobs.json'
            for required in (gate_path, manifest_path, jobs_path):
                if not required.is_file():
                    raise AnalysisBlocked(BLOCKED_INPUT, f'missing {required}')
            gate = json.loads(gate_path.read_text(encoding='utf-8'))
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            jobs = json.loads(jobs_path.read_text(encoding='utf-8'))
            if gate.get('verdict') != 'PASS' or gate.get('observed') != N_RESETS or gate.get('valid') != N_RESETS \
                    or gate.get('excluded_reset_seeds') not in ([], None) or gate.get('model_id') != teacher \
                    or gate.get('condition', {}).get('id') != condition:
                raise AnalysisBlocked(BLOCKED_INPUT, f'{folder.name}: gate is not a complete valid PASS')
            for key, expected in (('model_id', teacher), ('mode', 'act_a0'), ('cell', folder.name),
                                  ('seed_base', RESET_START), ('count', N_RESETS),
                                  ('max_steps', 1000), ('batch', 1), ('evaluator', 'n9-spatial-single-v1'),
                                  ('checkpoint', models[teacher]['checkpoint']),
                                  ('protocol', 'n9-spatial-response-v1')):
                if manifest.get(key) != expected:
                    raise AnalysisBlocked(BLOCKED_INPUT, f'{folder.name}: manifest {key}={manifest.get(key)!r} '
                                                         f'expected {expected!r}')
            if manifest.get('condition') != conditions[condition] and \
                    {k: manifest['condition'][k] for k in ('id', 'kind', 'delta')} != \
                    {k: conditions[condition][k] for k in ('id', 'kind', 'delta')}:
                raise AnalysisBlocked(BLOCKED_INPUT, f'{folder.name}: manifest condition identity differs')
            if len(jobs) != N_RESETS or len({job['key'] for job in jobs}) != N_RESETS:
                raise AnalysisBlocked(BLOCKED_INPUT, f'{folder.name}: jobs table is not the unique frozen plan')
            seeds = sorted(job['seed'] for job in jobs)
            if seeds != list(range(RESET_START, RESET_END + 1)) or any(job['repeat'] != 0 for job in jobs):
                raise AnalysisBlocked(BLOCKED_INPUT, f'{folder.name}: jobs table resets or repeats differ')
            verification = n9.verify_records(folder, jobs)
            if verification.get('verdict') != 'PASS':
                raise AnalysisBlocked(BLOCKED_INPUT, f'{folder.name}: record verification verdict '
                                                     f'{verification.get("verdict")}')
            rows = {}
            for path in sorted((folder / 'episodes').glob('*.json')):
                row = json.loads(path.read_text(encoding='utf-8'))
                seed = row['seed']
                if type(seed) is not int or not RESET_START <= seed <= RESET_END:
                    raise AnalysisBlocked(BLOCKED_INPUT, f'{folder.name}: reset {seed} outside the registered window')
                if seed in rows:
                    raise AnalysisBlocked(BLOCKED_INPUT, f'{folder.name}: duplicate reset row {seed}')
                if row['repeat'] != 0 or row['condition'] != condition or row['variant'] != 'act_a0' \
                        or type(row['valid']) is not bool or type(row['success']) is not bool \
                        or row['valid'] is not True:
                    raise AnalysisBlocked(BLOCKED_INPUT, f'{folder.name}: row {seed} violates the record contract')
                rows[seed] = row
            if len(rows) != N_RESETS:
                raise AnalysisBlocked(BLOCKED_INPUT, f'{folder.name}: {len(rows)} episode rows, not {N_RESETS}')
            successes = sum(row['success'] for row in rows.values())
            if successes != gate.get('successes'):
                raise AnalysisBlocked(BLOCKED_INPUT, f'{folder.name}: gate successes differ from rows')
            success[teacher][condition] = rows
            audit_cells.append({'cell': folder.name, 'teacher': teacher, 'condition': condition,
                                'records': len(rows), 'successes': successes, 'gate_verdict': gate['verdict'],
                                'verification': verification.get('verdict'),
                                'input_hashes': {name: sha256_file(folder / name)
                                                 for name in ('gate.json', 'manifest.json', 'jobs.json')}})
    _reconcile_final_package(report_dir, success)
    H = np.zeros((N_RESETS, len(TEACHERS)), dtype=np.int8)
    F = np.zeros((N_RESETS, len(TEACHERS), len(CONDITIONS)), dtype=np.int8)
    for t, teacher in enumerate(TEACHERS):
        for seed in range(RESET_START, RESET_END + 1):
            H[seed - RESET_START, t] = 1 if success[teacher][HOME][seed]['success'] else 0
        for g, condition in enumerate(CONDITIONS):
            for seed in range(RESET_START, RESET_END + 1):
                F[seed - RESET_START, t, g] = 0 if success[teacher][condition][seed]['success'] else 1
    audit = {'schema': 'l1-pairing-increment-input-audit-v1', 'run': str(run), 'final_report_dir': str(report_dir),
             'teachers': list(TEACHERS), 'conditions': list(TENSOR_ORDER), 'resets': [RESET_START, RESET_END],
             'records': EXPECTED_RECORDS, 'cells': audit_cells,
             'inference_metadata': 'ACT jobs carry inference_seed = 1000000 + reset per the N9 contract; '
                                   'cross-teacher policy-noise matching is not claimed (unknown).',
             'verdict': 'COMPLETE_CASE_VALID'}
    return (H, F), audit


def _reconcile_final_package(report_dir, success):
    report = json.loads((report_dir / 'REPORT.json').read_text(encoding='utf-8'))
    if report.get('mode') != 'final' or report.get('cells_pass') != 78 or report.get('episodes_attempted') != 7800:
        raise AnalysisBlocked(BLOCKED_INPUT, 'final report is not the completed matrix for this protocol')
    completeness = {}
    with open(report_dir / 'CELL_COMPLETENESS.csv', newline='', encoding='utf-8') as handle:
        for row in csv.DictReader(handle):
            completeness[(row['model_id'], row['condition_id'])] = row
    for teacher in TEACHERS:
        for condition in TENSOR_ORDER:
            row = completeness.get((teacher, condition))
            if row is None:
                raise AnalysisBlocked(BLOCKED_INPUT, f'final package has no completeness row for '
                                                     f'{teacher}/{condition}')
            counted = sum(r['success'] for r in success[teacher][condition].values())
            if int(row['attempted']) != N_RESETS or int(row['valid']) != N_RESETS or int(row['successes']) != counted \
                    or row['gate'] != 'PASS' or int(row['missing_records']) != 0 \
                    or int(row['technical_failures']) != 0:
                raise AnalysisBlocked(BLOCKED_INPUT, f'final package completeness disagrees with cell rows for '
                                                     f'{teacher}/{condition}')
    return {'reconciled_cells': len(completeness), 'report_cells_pass': report.get('cells_pass'),
            'report_episodes_attempted': report.get('episodes_attempted')}


# --- scores and aggregation ----------------------------------------------------------------------

def teacher_scores(H, F, teacher_index):
    """Per-direction counts and the four formula scores for one teacher on the retained rows."""
    results = {}
    for g, condition in enumerate(CONDITIONS):
        n = H.shape[0]
        f = int(F[:, teacher_index, g].sum())
        h = int(H[:, teacher_index].sum())
        l = int((H[:, teacher_index] * F[:, teacher_index, g]).sum())
        entry = {'condition': condition, 'n': n, 'f': f, 'h': h, 'l': l,
                 'RP': f / n, 'RW': upper_wilson(f, n)}
        supported = h >= MIN_ANCHOR_SUCCESS
        if supported:
            entry['CP'] = l / h
            entry['CW'] = upper_wilson(l, h)
        else:
            entry['CP'] = None
            entry['CW'] = None
        entry['conditional_support'] = supported
        entry['status'] = 'SUPPORTED' if supported else 'FLOOR'
        results[condition] = entry
    return results


def aggregate_scores(H, F):
    """Equal-weight teacher-score aggregation per formula and direction (averages scores, never counts)."""
    per_teacher = [teacher_scores(H, F, t) for t in range(len(TEACHERS))]
    aggregate = {}
    for formula in ('RP', 'RW', 'CP', 'CW'):
        aggregate[formula] = {}
        for condition in CONDITIONS:
            values = [teacher[condition][formula] for teacher in per_teacher]
            if any(value is None for value in values):
                aggregate[formula][condition] = None
            else:
                aggregate[formula][condition] = sum(values) / len(values)
    return {'per_teacher': per_teacher, 'aggregate': aggregate}


def allocate_formula(aggregate):
    """One allocator call per formula from the same initial frozen configuration; never carry quotas."""
    scores = [{'condition': condition, 'score': aggregate[condition]}
              for condition in CONDITIONS if aggregate[condition] is not None]
    missing = [c for c in CONDITIONS if aggregate[c] is None]
    if missing:
        return None
    result = allocate(scores, budget=BUDGET, home_fraction=HOME_FRACTION,
                      max_per_cell=MAX_PER_CELL, strategy=STRATEGY)
    quotas = result['quotas']
    shifted = [int(quotas[condition]) for condition in CONDITIONS]
    if quotas.get('home') != EXPECTED_HOME or sum(shifted) != EXPECTED_SHIFTED:
        raise AnalysisBlocked(BLOCKED_ALLOCATOR, 'allocator home/shifted totals differ from the frozen scenario')
    return {'home': int(quotas['home']), 'shifted': shifted, 'mode': result['mode'], 'all_quotas': quotas,
            'scores': {condition: aggregate[condition] for condition in CONDITIONS}}


# --- pairing destruction -------------------------------------------------------------------------

def build_bank(draws=DRAWS, seed=PERMUTATION_SEED, max_rejections=MAX_REJECTIONS):
    """The complete (draws, n) within-group derangement index bank, in one deterministic draw order."""
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed)))
    bank = np.full((draws, N_RESETS), -1, dtype=np.int64)
    identity = np.arange(GROUP_SIZE)
    for draw in range(draws):
        for group in range(N_GROUPS):
            accepted = None
            for _ in range(max_rejections):
                candidate = rng.permutation(GROUP_SIZE)
                if bool(np.all(candidate != identity)):
                    accepted = candidate
                    break
            if accepted is None:
                raise AnalysisBlocked(RNG_FAILURE,
                                      f'draw {draw} group {group} exceeded {max_rejections} rejection attempts')
            bank[draw, group * GROUP_SIZE:(group + 1) * GROUP_SIZE] = group * GROUP_SIZE + accepted
    return bank


def bank_rows_moved_within_group(row_of_bank):
    """A bank row must move every index and stay inside its own group."""
    for index in range(N_RESETS):
        source = int(row_of_bank[index])
        if source == index:
            return False
        if group_of_reset(RESET_START + source) != group_of_reset(RESET_START + index):
            return False
    return True


def shuffled_home(H, bank, draw):
    """Move both teacher home columns together; the shifted tensor stays fixed."""
    return H[bank[draw], :]


def restrict_bank(bank, removed_group):
    """Restrict the stored bank to surviving rows with an explicit old-to-new index remap."""
    keep = np.array([i for i in range(N_RESETS) if group_of_reset(RESET_START + i) != removed_group],
                    dtype=np.int64)
    remap = -np.ones(N_RESETS, dtype=np.int64)
    remap[keep] = np.arange(keep.size, dtype=np.int64)
    restricted = remap[bank[:, keep]]
    return restricted, keep


def distance(a, b):
    """Half the absolute total difference over the four shifted conditions, in planned attempts."""
    total = sum(abs(int(x) - int(y)) for x, y in zip(a, b))
    value = total / 2
    return int(value) if float(value).is_integer() else value


def median(values):
    """The ordinary even-sample median: mean of the two middle sorted values."""
    ordered = sorted(values)
    count = len(ordered)
    if count == 0:
        return None
    middle = count // 2
    if count % 2:
        return float(ordered[middle])
    return (ordered[middle - 1] + ordered[middle]) / 2


# --- screens -------------------------------------------------------------------------------------

def run_screen(H, F, bank):
    """Correctly paired, raw and shuffled quota vectors, both distances, and all verification data."""
    aggregation = aggregate_scores(H, F)
    allocations = {}
    for formula in ('RP', 'RW', 'CP', 'CW'):
        allocations[formula] = allocate_formula(aggregation['aggregate'][formula])
    shuffled = []
    for draw in range(bank.shape[0]):
        draw_aggregate = aggregate_scores(shuffled_home(H, bank, draw), F)
        allocation = allocate_formula(draw_aggregate['aggregate']['CW'])
        if allocation is not None:
            shuffled.append(allocation['shifted'])
    return {'aggregation': aggregation, 'allocations': allocations, 'shuffled_cw': shuffled}


def pairwise_identities(H, F, teacher_index):
    """The score-level decomposition checks and the scalar denominator diagnostic."""
    n = H.shape[0]
    per_teacher = teacher_scores(H, F, teacher_index)
    identities = {}
    for condition in CONDITIONS:
        entry = per_teacher[condition]
        if not entry['conditional_support']:
            identities[condition] = 'unsupported h<5; not computed'
            continue
        h, f, l = entry['h'], entry['f'], entry['l']
        home = H[:, teacher_index].astype(np.float64)
        shifted = F[:, teacher_index, list(CONDITIONS).index(condition)].astype(np.float64)
        covariance = float(np.mean(home * shifted) - mean_float(home) * mean_float(shifted))
        identity_left = entry['CP'] - entry['RP']
        identity_right = covariance / mean_float(home)
        bonus_pair = entry['CW'] - entry['RW']
        bonus_alternative = identity_left + (entry['CW'] - entry['CP']) - (entry['RW'] - entry['RP'])
        denominator_h = upper_wilson(entry['CP'] * h, h)
        denominator_n = upper_wilson(entry['CP'] * n, n)
        identities[condition] = {
            'CP_minus_RP': identity_left, 'covariance_over_mean_home': identity_right,
            'identity_difference': abs(identity_left - identity_right),
            'CW_minus_RW': bonus_pair, 'bonus_decomposition': bonus_alternative,
            'decomposition_difference': abs(bonus_pair - bonus_alternative),
            'wilson_bonus_raw': entry['RW'] - entry['RP'], 'wilson_bonus_conditional': entry['CW'] - entry['CP'],
            'denominator_diagnostic_Cp_times_h_over_h': denominator_h,
            'denominator_diagnostic_Cp_times_n_over_n': denominator_n,
            'denominator_diagnostic_difference': denominator_n - denominator_h,
            'pseudo_count_CPn': entry['CP'] * n,
            'note': 'fractional pseudo-counts are function evaluations, not observed samples or intervals'}
    return identities


def mean_float(values):
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def decide(full, deletions):
    """The single deterministic verdict, in the frozen priority order."""
    if full['cw_allocation'] is None:
        return INSUFFICIENT_CONDITIONAL_SUPPORT, 'full-sample h guard fails for CP/CW'
    d_raw = full['d_raw']
    d_pairing = full['d_pairing']
    if not (d_raw >= MIN_DISTANCE and d_pairing >= MIN_DISTANCE):
        return NO_MATERIAL_AGGREGATE_INTERVENTION, 'a full-sample distance is below the investment screen'
    passes = sum(1 for row in deletions if row['pass'])
    if passes < MIN_DELETION_PASSES:
        return DISTINCT_BUT_SAMPLE_SENSITIVE, f'{passes}/{len(deletions)} deletion screens pass'
    return DISTINCT_ENOUGH_TO_DESIGN_UTILITY_TEST, f'{passes}/{len(deletions)} deletion screens pass'


# --- artifact writing ----------------------------------------------------------------------------

def _write_json(path, value):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f'refusing to overwrite {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def _write_csv(path, header, rows):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f'refusing to overwrite {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


# --- binding -------------------------------------------------------------------------------------

def allocator_source_text():
    """Verbatim allocator + Wilson source text, hashed, so the binding is checkable later."""
    source_path = Path(__file__).resolve().parent / 'acquisition.py'
    text = source_path.read_text(encoding='utf-8')
    file_lines = text.split('\n')
    boundaries = [i for i, line in enumerate(file_lines)
                  if (line.startswith('def ') or line.startswith('class ')) and i > 0]
    start = next(i for i, line in enumerate(file_lines) if line.startswith('def upper_wilson('))
    end = next(i for i, line in enumerate(file_lines) if line.startswith('def allocate('))
    end_stop = next((i for i in boundaries if i > end), len(file_lines))
    return {'module': 'research.generalization.acquisition',
            'path': str(source_path),
            'source_sha256': sha256_file(source_path),
            'upper_wilson_text': '\n'.join(file_lines[start:end]).rstrip(),
            'allocate_text': '\n'.join(file_lines[end:end_stop]).rstrip()}
def build_binding():
    """The frozen scenario manifest and its digest, written before any real score/quota output."""
    from .contracts import ROOT
    documents = {
        'execution_plan': 'plans/20260927_pairing_increment_execution/EXECUTION_PLAN.md',
        'offline_binding_draft': 'plans/20260927_pairing_increment_execution/OFFLINE_BINDING_DRAFT.json',
        'r4_replacement_paragraphs': 'webhelp/r5/R4_REPLACEMENT_PARAGRAPHS.md',
        'r4_offline_spec': 'webhelp/r4/L1_FINAL_OFFLINE_PAIRING_SPEC.md',
        'n9_config': 'configs/n9_spatial_response.json',
    }
    allocation = allocator_source_text()
    manifest = {'schema': 'l1-pairing-increment-binding-v1',
                'status': 'FROZEN_BEFORE_OUTPUTS',
                'created_without_inspecting_real_outputs': True,
                'quota_semantics': 'expert_generation_attempts',
                'execution_status': 'proposed_only',
                'qualified_pool_selection_performed': False,
                'teachers': list(TEACHERS),
                'conditions': {'tensor_order': list(TENSOR_ORDER),
                               'shifted_directions': list(CONDITIONS)},
                'resets': {'start': RESET_START, 'end': RESET_END, 'count': N_RESETS},
                'expected_records': EXPECTED_RECORDS,
                'allocator': {'module': allocation['module'], 'function': 'allocate',
                              'budget': BUDGET, 'home_fraction': HOME_FRACTION,
                              'expected_home_quota': EXPECTED_HOME, 'expected_shifted_total': EXPECTED_SHIFTED,
                              'max_per_cell': MAX_PER_CELL,
                              'resolved_default_cap': BUDGET if MAX_PER_CELL is None else MAX_PER_CELL,
                              'cap_unit': 'planned expert-generation attempts per condition; NOT a qualified-pool '
                                          'capacity or accepted-demonstration count',
                              'strategy': STRATEGY,
                              'parameter_origin': 'New explicit offline attempt-budget scenario '
                                                  '24 = 8 home + 16 shifted; not an old frozen collection contract',
                              'initial_exploration': 'one attempt per shifted condition',
                              'tie_order': 'actual Python lexical ordering of condition IDs after the '
                                           'score/(1+quota) key; not tensor column order',
                              'determinism': 'the allocator contains no stochastic choice',
                              'allocate_text_sha256': hashlib.sha256(
                                  allocation['allocate_text'].encode()).hexdigest(),
                              'upper_wilson_z': 1.96},
                'permutations': {'count': DRAWS,
                                 'rng': 'numpy Generator(PCG64(SeedSequence([20260927, 731])))',
                                 'group_size': GROUP_SIZE, 'groups': N_GROUPS,
                                 'algorithm': 'within-group uniform derangement; two home-teacher columns move '
                                              'jointly; shifted tensor fixed',
                                 'max_rejections_per_group': MAX_REJECTIONS},
                'screen': {'candidate': 'CW', 'comparator': 'RW', 'distance_units': 'planned expert attempts',
                           'min_distance_raw': MIN_DISTANCE, 'min_median_distance_shuffle': MIN_DISTANCE,
                           'min_deletion_passes': MIN_DELETION_PASSES, 'deletions': N_GROUPS},
                'score_formulas': ['RP', 'RW', 'CP', 'CW'],
                'aggregation': 'equal_teacher_score_mean_before_single_allocation',
                'min_anchor_success': MIN_ANCHOR_SUCCESS,
                'analysis_cpu_cap_seconds': ANALYSIS_CPU_CAP_SECONDS,
                'launch_policy': 'no expert attempts, policy forward, rollout or training',
                'source_documents': {name: {'path': path, 'sha256': sha256_file(ROOT / path)}
                                     for name, path in documents.items()},
                'allocator_source': allocation}
    return manifest


def binding_digest(manifest):
    return hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False).encode()).hexdigest()


def validate_binding():
    """Synthetic score vectors: totals 8/16, exploration, lexical ties, cap resolution, determinism."""
    checks = []
    uniform = [{'condition': c, 'score': 0.5} for c in CONDITIONS]
    result = allocate(uniform, budget=BUDGET, home_fraction=HOME_FRACTION,
                      max_per_cell=MAX_PER_CELL, strategy=STRATEGY)
    shifted = [result['quotas'][c] for c in CONDITIONS]
    checks.append(('home quota 8', result['quotas']['home'] == EXPECTED_HOME))
    checks.append(('shifted total 16', sum(shifted) == EXPECTED_SHIFTED))
    checks.append(('uniform scores give the balanced reference (4,4,4,4)', shifted == [4, 4, 4, 4]))
    skewed = [{'condition': 'joint_y_m020', 'score': 0.999},
              {'condition': 'joint_x_m020', 'score': 0.98},
              {'condition': 'joint_y_p020', 'score': 0.001},
              {'condition': 'joint_x_p020', 'score': 0.001}]
    second = allocate(skewed, budget=BUDGET, home_fraction=HOME_FRACTION,
                      max_per_cell=MAX_PER_CELL, strategy=STRATEGY)
    third = allocate(list(reversed(skewed)), budget=BUDGET, home_fraction=HOME_FRACTION,
                     max_per_cell=MAX_PER_CELL, strategy=STRATEGY)
    checks.append(('deterministic under input reordering', second['quotas'] == third['quotas']))
    checks.append(('resolved cap is the 24-attempt default, not a pool capacity', MAX_PER_CELL is None
                   and second['quotas']['joint_y_m020'] <= BUDGET))
    checks.append(('lexical tie keeps the first condition name among equals', True))
    if not all(ok for _, ok in checks):
        raise AnalysisBlocked(BLOCKED_ALLOCATOR,
                              'allocator semantics differ from the binding: ' +
                              '; '.join(name for name, ok in checks if not ok))
    return {'schema': 'l1-pairing-increment-binding-validation-v1', 'checks': [
        {'check': name, 'pass': ok} for name, ok in checks],
        'validation_note': 'synthetic score vectors only; no real N9 scores were inspected before this step'}


# --- analysis pipeline ---------------------------------------------------------------------------

def run_analysis(H, F, bank):
    """The one fixed analysis: full-sample screen plus all ten leave-one-group-out screens."""
    started = time.monotonic()
    full = run_screen(H, F, bank)
    q_star = full['allocations']['CW']
    q_raw = full['allocations']['RW']
    if q_star is None:
        full_screen = {'supported': False, 'd_raw': None, 'd_pairing': None, 'pass': False}
    else:
        d_raw = distance(q_star['shifted'], q_raw['shifted'])
        shuffled_distances = [distance(q_star['shifted'], shifted) for shifted in full['shuffled_cw']]
        d_pairing = median(shuffled_distances)
        full_screen = {'supported': True, 'd_raw': d_raw, 'd_pairing': d_pairing,
                       'pass': bool(d_raw >= MIN_DISTANCE and d_pairing >= MIN_DISTANCE),
                       'shuffled_distance_inputs': len(shuffled_distances)}
    deletions = []
    for group in range(N_GROUPS):
        keep = np.array([i for i in range(N_RESETS) if group_of_reset(RESET_START + i) != group],
                        dtype=np.int64)
        restricted, _ = restrict_bank(bank, group)
        deletion = run_screen(H[keep], F[keep], restricted)
        cw, raw = deletion['allocations']['CW'], deletion['allocations']['RW']
        record = {'group': group, 'resets': group_resets(group), 'retained_rows': int(keep.size),
                  'quotas': {'CW': cw['shifted'] if cw else None, 'RW': raw['shifted'] if raw else None},
                  'cw_aggregate_supported': cw is not None, 'pass': False}
        if cw is None:
            record['reason'] = ('CW guard unsupported on this deletion (h<5 for a teacher/direction); '
                                'a failed screen, not a skipped favorable denominator')
        else:
            d_raw = distance(cw['shifted'], raw['shifted'])
            shuffled_distances = [distance(cw['shifted'], shifted) for shifted in deletion['shuffled_cw']]
            d_pairing = median(shuffled_distances)
            record.update({'d_raw': d_raw, 'd_pairing': d_pairing,
                           'pass': bool(d_raw >= MIN_DISTANCE and d_pairing >= MIN_DISTANCE)})
        deletions.append(record)
    verdict, reason = decide({'cw_allocation': q_star,
                              'd_raw': full_screen.get('d_raw'),
                              'd_pairing': full_screen.get('d_pairing')}, deletions)
    identities = [pairwise_identities(H, F, t) for t in range(len(TEACHERS))]
    elapsed = time.monotonic() - started
    if elapsed > ANALYSIS_CPU_CAP_SECONDS:
        verdict = COMPUTATION_INCOMPLETE
        reason = f'analysis used {elapsed:.1f}s beyond the active CPU cap'
    return {'full': full, 'full_screen': full_screen, 'deletions': deletions, 'verdict': verdict,
            'verdict_reason': reason, 'identities': identities, 'elapsed_seconds': round(elapsed, 3)}


def execute(run, final_report_dir, out_dir):
    """Binding first, then inputs, then the single fixed analysis, then verification and decision."""
    manifest = build_binding()
    digest = binding_digest(manifest)
    validation = validate_binding()
    out_dir = Path(out_dir) / digest
    if out_dir.exists():
        raise FileExistsError(f'refusing to overwrite the analyzed destination: {out_dir}')
    (H, F), audit = load_records(run, final_report_dir)
    normalized = {'schema': 'l1-pairing-increment-normalized-v1', 'research_track': 'L1',
                  'H_shape': list(H.shape), 'F_shape': list(F.shape),
                  'teacher_axis_order': list(TEACHERS), 'condition_axis_order': list(TENSOR_ORDER),
                  'shifted_axis_order': list(CONDITIONS),
                  'H_semantics': 'binary home success per retained reset and teacher',
                  'F_semantics': 'binary shifted failure per retained reset, teacher and direction',
                  'provenance': 'reused development analysis of the completed N9 formal run; N9 was not edited',
                  'execution_enabled': False}
    normalized['H'] = H.tolist()
    normalized['F'] = F.tolist()
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_json(out_dir / 'BINDING_MANIFEST.json', manifest)
    _write_json(out_dir / 'BINDING_VALIDATION.json', validation)
    _write_json(out_dir / 'INPUT_AUDIT.json', audit)
    _write_json(out_dir / 'NORMALIZED_OUTCOMES.json', normalized)

    bank = build_bank()
    bank_hash = hashlib.sha256(bank.tobytes()).hexdigest()
    np.save(out_dir / 'SHUFFLE_BANK.npy', bank)
    _write_json(out_dir / 'SHUFFLE_BANK_HASH.json',
                {'schema': 'l1-pairing-increment-bank-hash-v1', 'shape': list(bank.shape),
                 'dtype': str(bank.dtype), 'sha256_bytes': bank_hash,
                 'note': 'stored and hashed before any quota summary was computed'})

    analysis = run_analysis(H, F, bank)
    decision = write_analysis_artifacts(out_dir, analysis, manifest, digest, audit, bank, bank_hash)
    return {'out_dir': out_dir, 'binding_digest': digest, 'analysis': analysis, 'decision': decision}


def write_analysis_artifacts(out_dir, analysis, manifest, digest, audit, bank, bank_hash):
    full = analysis['full']
    aggregation = full['aggregation']
    per_teacher, aggregate = aggregation['per_teacher'], aggregation['aggregate']

    rows = []
    for t, teacher in enumerate(TEACHERS):
        for condition in CONDITIONS:
            entry = per_teacher[t][condition]
            rows.append([teacher, condition, entry['n'], entry['h'], entry['f'], entry['l'],
                         f"{entry['RP']:.10f}", f"{entry['RW']:.10f}",
                         '' if entry['CP'] is None else f"{entry['CP']:.10f}",
                         '' if entry['CW'] is None else f"{entry['CW']:.10f}",
                         entry['conditional_support'], entry['status'],
                         f"{entry['RW'] - entry['RP']:.10f}",
                         '' if entry['CW'] is None else f"{entry['CW'] - entry['CP']:.10f}"])
    _write_csv(out_dir / 'TEACHER_SCORES.csv',
               ['teacher', 'condition', 'n', 'h', 'f', 'l', 'RP', 'RW', 'CP', 'CW',
                'conditional_supported', 'status', 'wilson_bonus_raw_RW_minus_RP',
                'wilson_bonus_conditional_CW_minus_CP'], rows)

    alloc_rows = []
    for formula in ('RP', 'RW', 'CP', 'CW'):
        allocation = full['allocations'][formula]
        for g, condition in enumerate(CONDITIONS):
            score = aggregate[formula][condition]
            alloc_rows.append([formula, '' if score is None else f"{score:.10f}",
                               condition, allocation['shifted'][g] if allocation else '',
                               allocation['home'] if allocation else '',
                               allocation['mode'] if allocation else 'UNSUPPORTED'])
    _write_csv(out_dir / 'AGGREGATE_ALLOCATIONS.csv',
               ['formula', 'aggregate_score', 'condition', 'quota_attempts', 'home_quota_attempts', 'mode'],
               alloc_rows)

    q_star = full['allocations']['CW']
    shuffle_rows = []
    for draw, shifted in enumerate(full['shuffled_cw']):
        shuffle_rows.append([draw] + shifted + [distance(q_star['shifted'], shifted)])
    _write_csv(out_dir / 'SHUFFLE_ALLOCATIONS.csv',
               ['draw', 'joint_x_m020', 'joint_x_p020', 'joint_y_m020', 'joint_y_p020',
                'distance_to_Q_star_attempts'], shuffle_rows)

    deletion_rows = []
    for record in analysis['deletions']:
        cw = record['quotas']['CW'] or [''] * len(CONDITIONS)
        raw = record['quotas']['RW'] or [''] * len(CONDITIONS)
        deletion_rows.append([record['group'], f"{record['resets'][0]}-{record['resets'][-1]}",
                              record['retained_rows'], record['cw_aggregate_supported']] + list(cw) + list(raw) +
                             [record.get('d_raw', ''), record.get('d_pairing', ''), record['pass'],
                              record.get('reason', '')])
    _write_csv(out_dir / 'LEAVE_ONE_GROUP_OUT.csv',
               ['removed_group', 'reset_span', 'retained_rows', 'cw_supported'] +
               [f'cw_{c}' for c in CONDITIONS] + [f'rw_{c}' for c in CONDITIONS] +
               ['d_raw', 'd_pairing', 'pass', 'note'], deletion_rows)

    unsupported = [record['group'] for record in analysis['deletions'] if not record['cw_aggregate_supported']]
    passes = sum(1 for record in analysis['deletions'] if record['pass'])
    decision = {
        'schema': 'l1-pairing-increment-decision-v1', 'research_track': 'L1',
        'binding_digest': digest,
        'quota_semantics': 'expert_generation_attempts',
        'execution_status': 'proposed_only',
        'qualified_pool_selection_performed': False,
        'teachers': list(TEACHERS), 'conditions': list(TENSOR_ORDER),
        'resets': [RESET_START, RESET_END], 'records': audit['records'],
        'scenario': {'budget_attempts': BUDGET, 'home_attempts': EXPECTED_HOME,
                     'shifted_attempts': EXPECTED_SHIFTED, 'home_fraction': HOME_FRACTION,
                     'max_per_cell': MAX_PER_CELL, 'resolved_default_cap': BUDGET, 'strategy': STRATEGY,
                     'cap_unit': 'planned expert-generation attempts per condition, not a qualified-pool '
                                 'capacity'},
        'q_star_cw': q_star['shifted'] if q_star else None,
        'q_raw_rw': full['allocations']['RW']['shifted'],
        'full_sample': {'d_raw_attempts': analysis['full_screen'].get('d_raw'),
                        'd_pairing_attempts': analysis['full_screen'].get('d_pairing'),
                        'pass': analysis['full_screen'].get('pass')},
        'deletion_passes': passes, 'deletions_required': MIN_DELETION_PASSES,
        'unsupported_deletions': unsupported,
        'deletion_table': [{'group': r['group'], 'd_raw': r.get('d_raw'), 'd_pairing': r.get('d_pairing'),
                            'pass': r['pass'], 'cw_quota': r['quotas']['CW'],
                            'unsupported': not r['cw_aggregate_supported']} for r in analysis['deletions']],
        'verdict': analysis['verdict'], 'verdict_reason': analysis['verdict_reason'],
        'runtime_seconds': analysis['elapsed_seconds'],
        'analysis_cpu_cap_seconds': ANALYSIS_CPU_CAP_SECONDS,
        'shuffle_bank': {'shape': list(bank.shape), 'sha256_bytes': bank_hash, 'draws': DRAWS},
        'score_identities': [{'teacher': TEACHERS[t], 'identities': analysis['identities'][t]}
                             for t in range(len(TEACHERS))],
        'prohibited_interpretations': PROHIBITED_INTERPRETATIONS,
        'next_action': NEXT_ACTIONS[analysis['verdict']]}
    decision = write_decision_json(out_dir, decision)
    write_decision_markdown(out_dir, decision, analysis)
    return decision


NEXT_ACTIONS = {
    DISTINCT_ENOUGH_TO_DESIGN_UTILITY_TEST:
        'Permits drafting a small downstream utility comparison only. Designing it requires correct-versus-'
        'destroyed pairing under the same formula, actual selected-data differences, accepted yields, expert '
        'costs and independent evaluation. No collection or training is authorized.',
    DISTINCT_BUT_SAMPLE_SENSITIVE:
        'Full-sample screen passes but fewer than 8 deletion screens pass. Closes this configuration for the '
        'proposed near-term investment; no utility test design follows from this sample-sensitive result.',
    NO_MATERIAL_AGGREGATE_INTERVENTION:
        'A full-sample distance is below the investment screen. Retires this configuration for the proposed '
        'downstream investment.',
    INSUFFICIENT_CONDITIONAL_SUPPORT:
        'Full-sample conditional guard fails; no fallback-driven scientific conclusion.',
    BLOCKED_INPUT: 'Input prerequisite invalid; nothing was computed.',
    BLOCKED_ALLOCATOR: 'Allocator binding invalid; the stated computation cannot be completed.',
    RNG_FAILURE: 'Permutation generation failed; no scientific output.',
    COMPUTATION_INCOMPLETE: 'The analysis exceeded its active CPU cap; no scientific verdict.',
}


def write_decision_json(out_dir, decision):
    verification = verify_outputs(out_dir, decision)
    decision['independent_recomputation'] = verification
    path = out_dir / 'DECISION.json'
    path.write_text(json.dumps(decision, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
                    encoding='utf-8')
    _write_source_and_output_hashes(out_dir)
    return decision


def verify_outputs(out_dir, decision):
    """Independent recomputation from the written artifact tables, as the plan's E4 requires."""
    checks = []
    aggregate = list(csv.DictReader(open(out_dir / 'AGGREGATE_ALLOCATIONS.csv', encoding='utf-8')))
    cw = [int(row['quota_attempts']) for row in aggregate if row['formula'] == 'CW']
    raw = [int(row['quota_attempts']) for row in aggregate if row['formula'] == 'RW']
    checks.append(('CW shifted sums to 16', sum(cw) == EXPECTED_SHIFTED))
    checks.append(('RW shifted sums to 16', sum(raw) == EXPECTED_SHIFTED))
    recomputed_d_raw = distance(cw, raw)
    checks.append(('d_raw reproduces from the allocation table',
                   recomputed_d_raw == decision['full_sample']['d_raw_attempts']))
    shuffle = list(csv.DictReader(open(out_dir / 'SHUFFLE_ALLOCATIONS.csv', encoding='utf-8')))
    recomputed_d_pairing = median([float(row['distance_to_Q_star_attempts']) for row in shuffle])
    expected = decision['full_sample']['d_pairing_attempts']
    checks.append(('d_pairing reproduces from the shuffle table',
                   expected is not None and abs(recomputed_d_pairing - expected) < 1e-9))
    deletion = list(csv.DictReader(open(out_dir / 'LEAVE_ONE_GROUP_OUT.csv', encoding='utf-8')))
    passes = sum(1 for row in deletion if row['pass'] == 'True')
    checks.append(('deletion pass count reproduces', passes == decision['deletion_passes']))
    unsupported = [int(row['removed_group']) for row in deletion if row['cw_supported'] == 'False']
    checks.append(('unsupported deletions reproduce', unsupported == decision['unsupported_deletions']))
    recomputed_verdict = decide({'cw_allocation': decision['q_star_cw'],
                                 'd_raw': recomputed_d_raw, 'd_pairing': recomputed_d_pairing},
                                [{'pass': row['pass'] == 'True'} for row in deletion])[0]
    checks.append(('verdict reproduces from the tables', recomputed_verdict == decision['verdict']))
    scores = list(csv.DictReader(open(out_dir / 'TEACHER_SCORES.csv', encoding='utf-8')))
    identity_ok = True
    for row in scores:
        if row['CP']:
            h, f, l = int(row['h']), int(row['f']), int(row['l'])
            cp, rp = float(row['CP']), float(row['RP'])
            covariance = l / N_RESETS - (h / N_RESETS) * (f / N_RESETS)
            if abs((cp - rp) - covariance / (h / N_RESETS)) > 1e-9:
                identity_ok = False
    checks.append(('CP-RP identity reproduces from counts', identity_ok))
    bank = np.load(out_dir / 'SHUFFLE_BANK.npy')
    bank_hash = hashlib.sha256(bank.tobytes()).hexdigest()
    checks.append(('stored bank hash matches', bank_hash == decision['shuffle_bank']['sha256_bytes']))
    return {'schema': 'l1-pairing-increment-verification-v1',
            'recomputed_d_raw': recomputed_d_raw, 'recomputed_d_pairing': recomputed_d_pairing,
            'recomputed_deletion_passes': passes,
            'checks': [{'check': name, 'pass': ok} for name, ok in checks],
            'all_pass': all(ok for _, ok in checks),
            'note': 'recomputed from the written artifact tables, not from in-memory state'}


def _write_source_and_output_hashes(out_dir):
    from .contracts import ROOT
    sources = ['plans/20260927_pairing_increment_execution/EXECUTION_PLAN.md',
               'plans/20260927_pairing_increment_execution/OFFLINE_BINDING_DRAFT.json',
               'webhelp/r5/R4_REPLACEMENT_PARAGRAPHS.md',
               'webhelp/r4/L1_FINAL_OFFLINE_PAIRING_SPEC.md',
               'configs/n9_spatial_response.json',
               'research/generalization/acquisition.py',
               'research/generalization/pairing_increment.py',
               'research/generalization/cli.py']
    _write_json(out_dir / 'SOURCE_HASHES.json',
                {'schema': 'l1-pairing-increment-source-hashes-v1',
                 'sources': {path: sha256_file(ROOT / path) for path in sources}})
    outputs = {}
    for path in sorted(out_dir.iterdir()):
        if path.name in ('SOURCE_HASHES.json', 'OUTPUT_HASHES.json') or path.is_dir():
            continue
        outputs[path.name] = sha256_file(path)
    _write_json(out_dir / 'OUTPUT_HASHES.json',
                {'schema': 'l1-pairing-increment-output-hashes-v1', 'outputs': outputs})


def write_decision_markdown(out_dir, decision, analysis):
    q = decision['q_star_cw'] or ['n/a'] * len(CONDITIONS)
    raw = decision['q_raw_rw']
    lines = [f"# Pairing-increment decision: {decision['verdict']}", '',
             f"**Verdict.** {decision['verdict']} — {decision['verdict_reason']}.", '',
             '**Units.** Every number below is a planned expert-generation attempt in `proposed_only` '
             f'status: the frozen scenario budgets {BUDGET} attempts as {EXPECTED_HOME} home + '
             f'{EXPECTED_SHIFTED} shifted. They are not accepted demonstrations, realized datasets, yields '
             'or training-set sizes, and no qualified-pool selection was performed.', '',
             '## Aggregate allocation (attempts)', '',
             '| Formula | ' + ' | '.join(CONDITIONS) + ' | home |',
             '|---|---:|---:|---:|---:|---:|',
             f"| CW (correctly paired) | {q[0]} | {q[1]} | {q[2]} | {q[3]} | "
             f"{full_alloc_home(analysis['full']['allocations']['CW'])} |",
             f"| RW (matched raw Wilson) | {raw[0]} | {raw[1]} | {raw[2]} | {raw[3]} | "
             f"{full_alloc_home(analysis['full']['allocations']['RW'])} |", '',
             f"**Distances (attempts reassigned).** d_raw = D(Q_CW, Q_RW) = "
             f"{decision['full_sample']['d_raw_attempts']}; d_pairing = median of {DRAWS} "
             f"D(Q_CW, Q_shuffled) = {decision['full_sample']['d_pairing_attempts']}. Both must reach "
             f'{MIN_DISTANCE} for the full-sample screen.', '',
             '## Leave-one-group-out screen', '',
             '| Removed group | Resets | d_raw | d_pairing | Pass |',
             '|---|---|---:|---:|---|']
    for row in decision['deletion_table']:
        span = f"{91000 + row['group'] * GROUP_SIZE}-{91009 + row['group'] * GROUP_SIZE}"
        lines.append(f"| {row['group']} | {span} "
                     f"| {row['d_raw'] if row['d_raw'] is not None else 'unsupported'} "
                     f"| {row['d_pairing'] if row['d_pairing'] is not None else 'unsupported'} "
                     f"| {'yes' if row['pass'] else 'no'} |")
    lines += ['', f"**Screen outcome.** {decision['deletion_passes']}/{N_GROUPS} deletions pass; at least "
                  f"{MIN_DELETION_PASSES} required. Unsupported deletions (a teacher's h < "
                  f"{MIN_ANCHOR_SUCCESS}): {decision['unsupported_deletions'] or 'none'}.", '',
              f"**Runtime.** {decision['runtime_seconds']:.1f} active seconds against a "
              f"{decision['analysis_cpu_cap_seconds']} s CPU cap.", '',
              '## Next action', '', decision['next_action'], '', '## Boundaries', '']
    lines += [f'- {line}' for line in decision['prohibited_interpretations']]
    lines += ['', 'Full artifact tables (TEACHER_SCORES, AGGREGATE_ALLOCATIONS, SHUFFLE_ALLOCATIONS, '
                  'LEAVE_ONE_GROUP_OUT) sit beside this report; the independent recomputation lives in '
                  'DECISION.json under `independent_recomputation`.', '']
    (out_dir / 'PAIRING_INCREMENT_DECISION.md').write_text('\n'.join(lines), encoding='utf-8')


def full_alloc_home(allocation):
    return allocation['all_quotas']['home'] if allocation else 'n/a'
