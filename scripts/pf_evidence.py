"""Readers and statistics shared by the post-N6F evidence packages (PF-1, PF-2, PF-3).

Everything here is a read-only CPU walk of runs/. No module in this family imports torch,
takes the campaign lock, or writes inside a run directory. Deliverables land in a new dated
reports/ package, and writing to an existing file is refused rather than overwritten.
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'runs'
Z95 = 1.959963984540054

# What a run was for. This is a semantic role, not an execution result: whether a run finished,
# stopped or is still moving is read from its own receipts by execution_state() below. Attempts and
# rehearsals stay on disk and stay in the ledger, but never inside a rate claim.
ROLE = {
    'n6b_diffusion_eval': ('reference_incomplete',
                           'serial Diffusion evaluator; paused with no committed node'),
    'n6c_batched_eval': ('failed_attempt',
                         'first batching attempt; shrinking-batch observation-queue error'),
    'n6e_highpower_b10': ('failed_attempt',
                          'ACT anchor routed through the incompatible batched path'),
    'n6_coverage_diffusion': ('formal_partial_scope',
                              'group A is a registered scope; its group B continuation moved to '
                              'n6b/n6c, so the unstarted nodes are scope the run never held'),
    'student_campaign_20260910_095428_89133ce2': ('formal',
                                                  'the nine-student matrix; also the source of the '
                                                  'qualified expert data and the spatial '
                                                  'confirmation, both still relied on'),
    'campaign_20260906_133552_3b44e6f2': ('predecessor',
                                          'earlier campaign kept as history. Superseded as a '
                                          'headline result, not disowned: its expert collection '
                                          'and spatial confirmation remain in use'),
}
PROBE_PREFIXES = ('smoke_', 'expert_probe', 'expert_smoke', 'expert_validation', 'student_smoke',
                  'student_pilot', 'n6_prepare')


def role_of(entry: dict) -> tuple[str, str]:
    """What a run was for, derived from what it left behind unless a human note says otherwise.

    The static table exists only for facts a receipt cannot express, such as a superseded attempt or
    a paused reference run. Everything else is read: a directory with a registered plan and a
    receipt is a registered scope whose numbers may be quoted only if it also completed, while a
    directory with neither stays unknown. Nothing is allowed to default into looking finished.
    """
    name = entry['run']
    if name in ROLE:
        return ROLE[name]
    if name.startswith(PROBE_PREFIXES):
        return ('probe', 'rehearsal or probe, not published evidence')
    manifest = entry.get('manifest') or {}
    planned = bool(manifest.get('plan') or manifest.get('stage_plan'))
    committed = bool(entry.get('gated_nodes'))
    finished = bool((entry.get('terminal') or {}).get('status'))
    if (planned or committed) and (entry.get('manifest_present') or committed or finished):
        note = ('a run directory with registered work and committed gates; quotable only while it '
                'also reports COMPLETE with full PASS gates')
        if not entry.get('manifest_present'):
            note = (f'NO manifest.json: registration inferred from {entry["gated_nodes"]} committed '
                    'gate files. ' + note)
        return ('registered', note)
    return ('unknown', 'no registered plan, no committed gate and no terminal; excluded from '
                       'authoritative totals until a human states what it was for')


def execution_state(entry: dict) -> str:
    terminal, heartbeat = entry.get('terminal') or {}, entry.get('heartbeat') or {}
    state = terminal.get('status') or heartbeat.get('status') or 'NO_STATE'
    if state == 'COMPLETE':
        return 'COMPLETE'
    if state in ('RUNNING', 'PAUSED', 'FAILED'):
        return state
    if state == 'NO_STATE':
        return 'NO_RECEIPT'
    return str(state)


def quotable(entry: dict) -> bool:
    """A number may be quoted only from a registered formal scope that actually completed."""
    return entry['role'] in ('registered', 'formal', 'formal_partial_scope') \
        and entry['state'] == 'COMPLETE'


def read_json(path: Path):
    with open(path, encoding='utf-8') as handle:
        return json.load(handle)


def kind_of(directory: Path) -> str:
    if (directory / 'episodes').is_dir() or directory.name.startswith('eval'):
        return 'eval'
    if (directory / 'checkpoints').is_dir() or directory.name.startswith(('train', 'fit')):
        return 'train'
    return 'other'


def load_runs() -> list[dict]:
    """One entry per run directory, oldest name first.

    A missing manifest is recorded rather than a reason to skip: the earliest campaigns wrote
    their registration somewhere else, and a ledger that silently drops them is not canonical.
    """
    out = []
    for run in sorted(p for p in RUNS.iterdir() if p.is_dir()):
        manifest = run / 'manifest.json'
        entry = {'run': run.name, 'path': run, 'manifest': read_json(manifest) if manifest.is_file() else {},
                 'manifest_present': manifest.is_file(),
                 'terminal': read_json(run / 'terminal.json') if (run / 'terminal.json').is_file() else None,
                 'heartbeat': read_json(run / 'heartbeat.json') if (run / 'heartbeat.json').is_file() else None}
        entry['gated_nodes'] = sum(1 for child in run.iterdir()
                                   if child.is_dir() and (child / 'gate.json').is_file())
        entry['role'], entry['role_reason'] = role_of(entry)
        entry['state'] = execution_state(entry)
        out.append(entry)
    return out


def node_dir(run: Path, node: str) -> Path:
    return run / node


def frozen_identity(entry: dict) -> dict:
    """The identity block a run froze for itself, if it recorded one."""
    identity = entry['manifest'].get('identity')
    return identity if isinstance(identity, dict) else {}


def run_config(entry: dict) -> tuple[dict, str]:
    """The registered config, and where it was taken from.

    Preference order is a provenance decision, not a convenience: a run's own frozen copy describes
    what executed, while config_path points at a file that can be edited afterwards. A fallback to
    the mutable path is therefore reported, never used silently.
    """
    manifest = entry['manifest']
    if isinstance(manifest.get('config'), dict) and manifest['config']:
        return manifest['config'], 'embedded manifest.config'
    frozen = frozen_identity(entry).get('config')
    if isinstance(frozen, dict) and frozen:
        return frozen, 'embedded identity.config'
    path = manifest.get('config_path')
    if isinstance(path, str) and path:
        target = Path(path)
        if not target.is_absolute():
            target = ROOT / path
        if target.is_file():
            return read_json(target), f'MUTABLE PATH FALLBACK: {path}'
    return {}, 'absent'


def run_code_scope(entry: dict) -> str:
    """Short id for the frozen code fingerprint, or an explicit marker that none was recorded.

    Hashing an absent key produced a real-looking digest for every run that lacked one, which
    made different provenance states collapse into one identity.
    """
    code = entry['manifest'].get('code')
    if not code:
        code = frozen_identity(entry).get('code')
    if not code:
        return 'NO_CODE_IDENTITY'
    blob = json.dumps(code, sort_keys=True).encode('utf-8')
    return hashlib.sha256(blob).hexdigest()[:12]


def run_nodes(entry: dict) -> tuple[list[dict], str]:
    """Registered work, normalised across the two manifest shapes the campaign has used."""
    manifest = entry['manifest']
    for key in ('plan', 'stage_plan'):
        stages = manifest.get(key)
        if isinstance(stages, list) and stages:
            return [dict(node, registered=True) for node in stages], f'manifest.{key}'
    return [], 'absent'


def directory_nodes(entry: dict) -> list[dict]:
    """Node-shaped directories that hold evidence, registered or not. A ledger that only reads the
    plan cannot notice that something produced records outside it."""
    out = []
    for child in sorted(p for p in entry['path'].iterdir() if p.is_dir()):
        if ((child / 'episodes').is_dir() or (child / 'gate.json').is_file()
                or (child / 'terminal.json').is_file()):
            out.append({'id': child.name, 'kind': kind_of(child), 'registered': False})
    return out


def gate_of(directory: Path) -> dict | None:
    path = directory / 'gate.json'
    return read_json(path) if path.is_file() else None


def records_of(directory: Path) -> list[dict]:
    out = []
    folder = directory / 'episodes'
    if not folder.is_dir():
        return out
    for path in sorted(folder.glob('*.json')):
        try:
            out.append(read_json(path))
        except (ValueError, OSError):
            out.append({'key': path.stem, '_unreadable': True})
    return out


def trace_count(directory: Path) -> int:
    folder = directory / 'traces'
    return len(list(folder.glob('*.npz'))) if folder.is_dir() else 0


def dose_of(arm: object) -> int | None:
    """Demonstration count. N5 names arms by number, N6/N6C-F by 'dNN', and N6A's tgt5f carries
    no dose at all, so it must not be read as five demonstrations."""
    if isinstance(arm, bool):
        return None
    if isinstance(arm, int):
        return arm
    if not isinstance(arm, str):
        return None
    match = re.fullmatch(r'd(\d+)', arm)
    return int(match.group(1)) if match else None


def seed_window(entry: dict, config: dict) -> tuple[int | None, int | None]:
    count = config.get('eval_count') or config.get('eval_count_a') or config.get('eval_count_b')
    base = config.get('eval_seed_base')
    if base is None:
        group = entry.get('group')
        if group == 'a':
            base, count = config.get('eval_seed_base_a'), config.get('eval_count_a')
        elif group == 'b':
            base, count = config.get('eval_seed_base_b'), config.get('eval_count_b')
    return base, count


def wilson(successes: int, valid: int, z: float = Z95):
    if valid <= 0:
        return None
    ph = successes / valid
    denom = 1 + z * z / valid
    centre = (ph + z * z / (2 * valid)) / denom
    spread = z * math.sqrt(ph * (1 - ph) / valid + z * z / (4 * valid * valid)) / denom
    return (ph, max(0.0, centre - spread), min(1.0, centre + spread))


def mcnemar_p_two_sided(b: int, c: int) -> float:
    """Exact two-sided McNemar on the discordant pair counts (b = A only, c = B only)."""
    m = b + c
    if m == 0:
        return 1.0
    tail = sum(math.comb(m, k) for k in range(min(b, c) + 1)) / 2.0 ** m
    return min(1.0, 2.0 * tail)


def _rejection_floor(n_pairs: int, alpha: float) -> list[int]:
    """largest min(gain, loss) that still rejects, indexed by the discordant total m = gain + loss."""
    key = (n_pairs, round(alpha, 9))
    cached = _FLOOR_CACHE.get(key)
    if cached is not None:
        return cached
    floor = [-1] * (2 * n_pairs + 1)
    for m in range(2 * n_pairs + 1):
        for lo in range(m // 2 + 1):
            tail = sum(math.comb(m, k) for k in range(lo + 1)) / 2.0 ** m
            if min(1.0, 2.0 * tail) <= alpha:
                floor[m] = lo
            else:
                break
    _FLOOR_CACHE[key] = floor
    return floor


_FLOOR_CACHE: dict = {}


def _binom_pmf(n: int, p: float) -> list[float]:
    if p <= 0.0:
        return [1.0] + [0.0] * n
    if p >= 1.0:
        return [0.0] * n + [1.0]
    return [math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n + 1)]


def power_exact_mcnemar_paired(n: int, p_gain: float, p_loss: float, alpha: float = 0.05) -> float:
    """Exact power of two-sided McNemar under the matched-pair trinomial model.

    Each of the n pairs falls in exactly one of three cells: the follow-up wins with probability
    p_gain, the baseline wins with p_loss, or they tie. The discordant total therefore comes first,
    M ~ Bin(n, p_gain + p_loss), and the split of those M discordances is Bin(M, p_gain / q). This
    is what a paired design actually samples. Modelling the two discordant counts as independent
    Binomials - which an earlier version of this file did - lets the pair (gain, loss) exceed n.
    """
    for name, value in (('p_gain', p_gain), ('p_loss', p_loss)):
        if value < 0 or value > 1:
            raise ValueError(f'{name} must be a probability, got {value}')
    q = p_gain + p_loss
    if q > 1.0:
        raise ValueError(f'p_gain + p_loss = {q} exceeds 1; the trinomial cells must fit one draw')
    if q <= 0.0:
        return 0.0
    floor = _rejection_floor(n, alpha)
    total = 0.0
    share = p_gain / q
    for m, p_m in enumerate(_binom_pmf(n, q)):
        if p_m == 0.0:
            continue
        for gain, p_g in enumerate(_binom_pmf(m, share)):
            if p_g == 0.0:
                continue
            if min(gain, m - gain) <= floor[m]:
                total += p_m * p_g
    return total


def discordance_sensitivity(n: int, *, target_power: float = 0.8, alpha: float = 0.05,
                            loss_rates=(0.0, 0.01, 0.02, 0.05, 0.10)):
    """How large a true gain rate must be to reach the target power, per assumed loss rate.

    There is no defensible single number here. The reverse-discordant rate is not determined by the
    observed baseline marginal, so this returns a table over explicit assumptions instead of one
    headline threshold, and every consumer must present it as a sensitivity statement. It is also
    not prospective power: computed after the outcomes were seen, it can describe precision but can
    never certify a null result.

    Everything after `n` is keyword-only on purpose. PF-2 used to call
    `discordance_sensitivity(n, loss / n)`, so an observed reverse-discordance rate landed in
    `target_power` and the report still printed "target power 0.8" above a table computed for
    0.02-0.03. A positional call can no longer be written, and every row carries the `target_power`
    and `alpha` it was computed under so the prose can be rendered from the returned metadata
    instead of from a literal.
    """
    if not 0 < target_power < 1:
        raise ValueError(f'target_power must be a probability, got {target_power!r}')
    if not 0 < alpha < 1:
        raise ValueError(f'alpha must be a probability, got {alpha!r}')
    rows = []
    for loss in loss_rates:
        if not 0 <= loss < 1:
            raise ValueError(f'assumed loss rate must lie in [0, 1), got {loss!r}')
        found = None
        for step in range(1, 501):
            gain = step / 1000.0
            if gain + loss > 1.0:
                break
            if power_exact_mcnemar_paired(n, gain, loss, alpha) >= target_power:
                found = gain
                break
        difference = None if found is None else round(found - loss, 6)
        rows.append({'assumed_loss_rate': loss,
                     'detectable_gain_rate': found,
                     'detectable_risk_difference': difference,
                     # A negative difference is not a claim about detecting an improvement: at that
                     # assumed loss rate the test already reaches the target power on the loss side
                     # before any gain exists.
                     'power_comes_from': None if difference is None else (
                         'gain' if difference > 0 else 'loss' if difference < 0 else 'either side'),
                     'pairs': n, 'alpha': alpha, 'target_power': target_power})
    return rows


def holm_adjust(pvalues: list[float]) -> list[float]:
    """Holm step-down adjusted p values over one declared family, order preserving.

    pf4_n7_matrix.py adjusts its frozen families; this is the same rule for the PF-2 contrast
    families, whose size is the number of analysed cells of one arm on one window.
    """
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted = [None] * len(pvalues)
    running = 0.0
    for rank, index in enumerate(order):
        candidate = min(1.0, (len(pvalues) - rank) * pvalues[index])
        running = max(running, candidate)
        adjusted[index] = round(running, 12)
    return adjusted


def clopper_pearson(successes: int, n: int, alpha: float = 0.05):
    """Exact binomial interval by bisection on the tail probabilities. No normal approximation."""
    if n <= 0:
        raise ValueError('clopper_pearson needs a positive denominator')
    if not 0 <= successes <= n:
        raise ValueError(f'{successes} is outside 0..{n}')
    tail = alpha / 2.0

    def geq(k, p):                      # P(X >= k)
        return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))

    def leq(k, p):                      # P(X <= k)
        return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(0, k + 1))

    if successes == 0:
        low = 0.0
    else:
        lo, hi = 0.0, 1.0
        for _ in range(80):
            mid = (lo + hi) / 2
            if geq(successes, mid) > tail:
                hi = mid          # p too large: the upper tail is heavier than alpha/2
            else:
                lo = mid
        low = (lo + hi) / 2
    if successes == n:
        high = 1.0
    else:
        lo, hi = 0.0, 1.0
        for _ in range(80):
            mid = (lo + hi) / 2
            if leq(successes, mid) > tail:
                lo = mid          # p too small: the lower cumulative is still above alpha/2
            else:
                hi = mid
        high = (lo + hi) / 2
    return low, high


def paired_risk_difference(gain: int, loss: int, n: int) -> dict:
    """Matched risk difference from discordant counts, with two explicitly named intervals.

    delta   = (gain - loss) / n, the difference of two paired proportions.
    wald    = delta +/- z * SE, where SE is the standard error of the sample mean of the paired
              difference D in {-1, 0, +1}, using the n-1 sample-variance convention. This is a
              Wald interval; it is not score-based and it is not exact, and it degenerates to zero
              width when every pair is tied, which is a limitation of the method rather than
              evidence of no uncertainty.
    cp_bound= exact Clopper-Pearson endpoints for gain/n and loss/n, subtracted across. Each
              marginal interval is computed at alpha_total/2 (a 97.5% interval for the 95%
              target), so the union bound over the two marginals guarantees at least
              1 - alpha_total joint coverage -- the conservative claim the label makes is the
              one the construction actually delivers. It is offered because it behaves honestly
              at the boundary.

    Both intervals are reported; nothing here is called a Miettinen interval.
    """
    if n <= 0:
        raise ValueError('paired_risk_difference needs at least one matched pair')
    if gain < 0 or loss < 0:
        raise ValueError(f'counts must be non-negative, got gain={gain} loss={loss}')
    if gain + loss > n:
        raise ValueError(f'gain + loss = {gain + loss} exceeds the {n} matched pairs; the two '
                         'discordant cells are mutually exclusive by construction')
    delta = (gain - loss) / n
    sum_squares = gain + loss                      # D^2 is 1 exactly on the discordant pairs
    sample_variance = (sum_squares - n * delta * delta) / (n - 1) if n > 1 else float('nan')
    se = math.sqrt(max(sample_variance, 0.0) / n)
    alpha_total = 0.05
    alpha_component = alpha_total / 2.0
    low_gain, high_gain = clopper_pearson(gain, n, alpha_component)
    low_loss, high_loss = clopper_pearson(loss, n, alpha_component)
    return {'estimate': delta,
            'standard_error': se,
            'variance_convention': 'sample variance of the paired difference, denominator n-1, '
                                   'divided by n for the standard error of the mean',
            'method': 'mean of paired {-1,0,1} differences; Wald interval from that standard error',
            'wald_interval': [delta - Z95 * se, delta + Z95 * se],
            'method_conservative': 'exact Clopper-Pearson endpoints per discordant cell at '
                                   'alpha=alpha_total/2 each, subtracted across; the union bound '
                                   'over the two marginals then guarantees at least '
                                   '1 - alpha_total joint coverage, wider than necessary',
            'confidence_target': 1.0 - alpha_total,
            'alpha_total': alpha_total,
            'alpha_component': alpha_component,
            'cp_bound_interval': [low_gain - high_loss, high_gain - low_loss],
            'pairs': n, 'gain': gain, 'loss': loss, 'boundary': (gain + loss == 0)}


# Each stage owns its own subdirectory inside one versioned package, and its write-once check
# looks only at its own files. A shared flat directory made the three stages block each other:
# running PF-2 into a package PF-1 had already written failed on PF-1's filename.
#
# Names are grouped into families, because one stage can serve more than one study and a package
# that holds only one of them is complete, not deficient: PF-4 carried the N7 matrix and now also
# carries the N8-B matrix. An earlier index printed every name it knew, so an N8 package was
# described as missing four N7 files it was never meant to hold.
STAGE_FAMILIES = {
    'pf1': (('EVIDENCE_LEDGER.csv', 'PROTOCOL_DIFFERENCES.md', 'VERIFICATION.json',
             'RETENTION_INVENTORY.json', 'LABEL_ARTIFACTS.json', 'FINAL_N6F_ACCEPTANCE.json',
             'ASSET_INVENTORY.json'),),
    'pf2': (('paired_budget_contrasts.csv', 'paired_validity_audit.json', 'N6F_INTERPRETATION.md'),),
    'pf3': (('LATER_PATH_CONTRACT_AUDIT.json', 'LATER_PATH_CONTRACT_AUDIT.md'),),
    'pf4': (('N7_CONTRAST_MATRIX.json', 'N7_MATCHED_COMPARISONS.csv', 'N7_PAIRING_AUDIT.json',
             'N7_MATCHED_REPORT.md'),
            ('N8B_CONTRAST_MATRIX.json', 'N8B_MATCHED_COMPARISONS.csv', 'N8B_PAIRING_AUDIT.json',
             'N8B_MATCHED_REPORT.md')),
}
STAGE_FILES = {stage: tuple(name for family in families for name in family)
               for stage, families in STAGE_FAMILIES.items()}
# A PF-2 contrast writes into pf2/<contrast>/, so these are the names registered *inside* one.
# The interpretation file is named after the follow-up run it reads, so it is matched by suffix
# rather than pinned: requiring one is a real check, requiring one spelling is not.
CONTRAST_REQUIRED = ('paired_budget_contrasts.csv', 'paired_validity_audit.json')
INTERPRETATION_SUFFIX = '_INTERPRETATION.md'


def prepare_out_dir(path: Path, allow_existing: bool, stage: str = 'pf1') -> Path:
    """Dated analysis packages are write-once; rehearsals may reuse a scratch directory."""
    path.mkdir(parents=True, exist_ok=True)
    if not allow_existing:
        for name in STAGE_FILES[stage]:
            if (path / name).is_file():
                raise SystemExit(f'{path / name} already exists; pass --overwrite only for a rehearsal')
    return path


def package_root(explicit: str | None = None) -> Path:
    """One versioned final package holding every stage in its own subdirectory.

    Without an explicit name the newest existing post_n6f_final_v* package is reused, so running
    PF-1 then PF-2 lands both in one place instead of creating two half-populated packages. A
    defective package is never repaired in place: the version goes up and the old one is left.
    """
    if explicit:
        return Path(explicit) if Path(explicit).is_absolute() else ROOT / explicit
    reports = ROOT / 'reports'
    existing = sorted(p for p in reports.glob('post_n6f_final_v*') if p.is_dir())
    if existing:
        return existing[-1]
    return reports / ('post_n6f_final_v2_' + dt.date.today().strftime('%Y%m%d'))


def stage_directory(stage: str, out: str | None = None, package: str | None = None) -> Path:
    if out:
        return Path(out) if Path(out).is_absolute() else ROOT / out
    return package_root(package) / stage


# One directory per declared PF-2 contrast. The name is validated rather than free text, so a typo
# cannot mint a new evidence directory, and the launcher generator can pin the four registered
# contrasts without repeating their arguments in four places.
PF2_CONTRASTS = {
    'schedule_S_minus_D': 'N8-A (1000 updates, cosine over 4000) against N6D (1000 updates, cosine over 1000)',
    'duration_F_minus_S': 'N6F (4000 updates) against N8-A (1000 updates) at the same cosine denominator',
    'combined_reference': 'N6F (4000 updates) against N6D (1000 updates), the budget-plus-schedule contrast',
    'new4_within_seed_recipe': 'the four new optimizer seeds, 4000 updates against 1000 updates',
}


def contrast_directory(contrast: str, out: str | None = None, package: str | None = None) -> Path:
    """Resolve one PF-2 contrast to its own directory, or refuse.

    PF-2 used to send every contrast to `<package>/pf2` under fixed filenames, so the N8-A schedule
    contrast and the four-seed replication contrast could not both exist: the second one was refused
    by the write-once rule. The result belongs to exactly one contrast, so its destination is named
    after that contrast and may not leave the project directory.

    The name is checked before the destination, not instead of it: an `--out` override moves where a
    registered contrast lands, it does not license an unregistered name. A caller that genuinely
    wants a one-off analysis passes `contrast=None` and keeps the free destination.
    """
    if contrast is not None and contrast not in PF2_CONTRASTS:
        raise SystemExit(f'unknown PF-2 contrast {contrast!r}; known: {sorted(PF2_CONTRASTS)}')
    if out:
        path = Path(out)
        path = path if path.is_absolute() else ROOT / path
    else:
        path = package_root(package) / 'pf2' / contrast
    resolved = path.resolve()
    if not resolved.is_relative_to(ROOT.resolve()):
        raise SystemExit(f'refusing to analyse into a directory outside the project: {path}')
    return path


def _size_and_hash(path: Path) -> str:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    return f'{path.stat().st_size} bytes, sha256 {digest}'


def _linked(name: str, rel: str, path: Path, suffix: str = '') -> str:
    return f'- [{name}]({rel}) - {_size_and_hash(path)}{suffix}'


def stage_entries(stage: str, folder: Path) -> tuple[list, list, bool]:
    """Split one stage directory into (files to list, registered names missing, per-contrast layout).

    The index used to be generated from the fixed name list alone, which produced two kinds of false
    statement: `N6F_INTERPRETATION.md - not written` above an interpretation file that did exist in a
    contrast subdirectory, and no line at all for a root-level synthesis document. Layout is therefore
    read from disk first. Only a family with at least one file present here is treated as belonging to
    this package, and within such a family an absent name is a real gap.
    """
    subdirs = sorted(p for p in folder.iterdir() if p.is_dir())
    flat = sorted(p for p in folder.iterdir() if p.is_file())
    present = {p.name: p for p in flat}
    required = [name for family in STAGE_FAMILIES[stage]
                if any(name in present for name in family) for name in family]
    missing = [name for name in required if name not in present]
    found = [present[name] for name in required if name in present]
    extra = [p for p in flat if p.name not in STAGE_FILES[stage]]
    return found + extra, missing, bool(subdirs)


def write_index(package: Path, required: tuple = (), reading_order: list | None = None) -> Path:
    """INDEX.md is derived from the package contents, so any later stage may regenerate it.

    Links are relative to the package, so the index opens what it names from a Markdown viewer. A file
    this package is required to carry but does not is called out; a file that merely does not apply to
    this package is not reported as missing.
    """
    package = Path(package)
    lines = [f'# Evidence package {package.name}', '',
             f'Regenerated {dt.datetime.now().astimezone().isoformat(timespec="seconds")} by '
             '`pf_evidence.write_index`. This file is derived; the stage outputs beside it are not, '
             'and each of those is write-once.', '']
    root_files = sorted(p for p in package.iterdir() if p.is_file() and p.name != 'INDEX.md')
    absent_required = [name for name in required if not (package / name).exists()
                       and not any((package / s / name).exists() for s in STAGE_FILES)]
    if root_files or absent_required:
        lines += ['## Package root', '']
        for path in root_files:
            lines.append(_linked(path.name, path.name, path))
        for name in absent_required:
            lines.append(f'- `{name}` - **MISSING: this package is required to carry it**')
        lines.append('')
    for stage in sorted(STAGE_FILES):
        folder = package / stage
        if not folder.is_dir():
            continue
        entries, missing, _ = stage_entries(stage, folder)
        lines += [f'## {stage}/', '']
        for path in entries:
            suffix = '' if path.name in STAGE_FILES[stage] else ' *(name not in the registered list)*'
            lines.append(_linked(path.name, f'{stage}/{path.name}', path, suffix))
        for name in missing:
            lines.append(f'- `{name}` - **MISSING: a registered {stage} output**')
        for sub in sorted(p for p in folder.iterdir() if p.is_dir()):
            contents = sorted(p for p in sub.iterdir() if p.is_file())
            heading = f'### {stage}/{sub.name}/'
            if stage == 'pf2' and sub.name in PF2_CONTRASTS:
                heading += f' {PF2_CONTRASTS[sub.name]}'
            elif stage == 'pf2':
                heading += ' *(not a registered PF-2 contrast name)*'
            lines += ['', heading, '']
            if not contents:
                lines += ['- empty directory', '']
                continue
            have = {p.name for p in contents}
            for path in contents:
                rel = f'{stage}/{sub.name}/{path.name}'
                registered = path.name in CONTRAST_REQUIRED or path.name.endswith(INTERPRETATION_SUFFIX)
                suffix = '' if registered else ' *(name not in the registered list)*'
                lines.append(_linked(f'{sub.name}/{path.name}', rel, path, suffix))
            for name in CONTRAST_REQUIRED:
                if name not in have:
                    lines.append(f'- `{sub.name}/{name}` - **MISSING: a registered contrast output**')
            if not any(n.endswith(INTERPRETATION_SUFFIX) for n in have):
                lines.append(f'- `{sub.name}/*{INTERPRETATION_SUFFIX}` - absent (optional narrative)')
            lines.append('')
    lines += ['## Reading order', '']
    lines += list(reading_order) if reading_order else [
        'No package-specific reading order was supplied, so none is claimed here. Pass '
        '`reading_order` when the package has one.']
    lines += ['', 'Superseded material: `.runtime/pf1_rehearsal`, `.runtime/pf2_rehearsal` and '
                '`.runtime/pf3_rehearsal` are code rehearsals, and the PF-2 rehearsal analysed seed '
                '4201 only. A paper cites this package, never a rehearsal directory.', '']
    package.mkdir(parents=True, exist_ok=True)
    path = package / 'INDEX.md'
    path.write_text('\n'.join(lines), encoding='utf-8')
    return path


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> int:
    with open(path, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return len(rows)


def write_json(path: Path, payload) -> None:
    with open(path, 'w', encoding='utf-8') as handle:
        json.dump(payload, handle, indent=1, sort_keys=True, ensure_ascii=False)


def human_rate(successes: int, valid: int) -> str:
    return f'{successes}/{valid}' if valid else f'{successes}/0'


def gib(size_bytes: int) -> float:
    return round(size_bytes / 1024 ** 3, 3)


def dir_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob('*') if f.is_file())
