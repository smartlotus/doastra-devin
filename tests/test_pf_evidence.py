"""Tests for the post-N6F evidence packages: PF-1 ledger, PF-2 paired contrast, PF-3 audit,
PF-4 frozen N7 design.

The statistical helpers are checked against references written independently here - a raw paired
vector for the standard error, an explicit enumeration over trinomial outcomes for the power - and
not against a restatement of the production formula. An earlier revision of this file did exactly
that and stayed green over a standard error that was too large by sqrt(n), which is the failure
mode the 2026-09-19 review recorded as F1.

The trace audit is driven by synthetic npz files including deliberately corrupted ones, and the
strict pairing paths are driven by fixtures that should refuse. A check that cannot fail is not
evidence.
"""
import itertools
import json
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'src'))

import pf_evidence as ev            # noqa: E402
import pf1_ledger as pf1            # noqa: E402
import pf2_paired as pf2            # noqa: E402
import pf3_contract as pf3          # noqa: E402
import pf4_n7_matrix as pf4         # noqa: E402


def reference_wilson(k, n, z=ev.Z95):
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p, max(0.0, centre - half), min(1.0, centre + half)


def reference_mcnemar(b, c):
    m = b + c
    if not m:
        return 1.0
    tail = sum(math.comb(m, k) for k in range(min(b, c) + 1)) / 2.0 ** m
    return min(1.0, 2 * tail)


def reference_paired_stats(D):
    """Textbook statistics on a raw paired-difference vector: mean, s/sqrt(n), Wald interval."""
    n = len(D)
    mean = sum(D) / n
    ss = sum((d - mean) ** 2 for d in D)
    se = math.sqrt(ss / (n - 1) / n)
    return mean, se, mean - ev.Z95 * se, mean + ev.Z95 * se


def reference_multinomial_power(n, p_gain, p_loss, alpha=0.05):
    """Enumerate every outcome of n trinomial pairs. Slow on purpose: it shares no code path."""
    p_tie = 1.0 - p_gain - p_loss
    total = 0.0
    for cells in itertools.product(['gain', 'loss', 'tie'], repeat=n):
        probability = 1.0
        gain = loss = 0
        for cell in cells:
            if cell == 'gain':
                gain += 1
            elif cell == 'loss':
                loss += 1
            probability *= {'gain': p_gain, 'loss': p_loss, 'tie': p_tie}[cell]
        if probability == 0.0:
            continue
        if reference_mcnemar(gain, loss) <= alpha:
            total += probability
    return total


class StatisticsTests(unittest.TestCase):
    def test_wilson_matches_a_direct_computation(self):
        for k, n in ((0, 148), (4, 148), (37, 149), (148, 148), (1, 20)):
            self.assertEqual(tuple(round(x, 12) for x in ev.wilson(k, n)),
                             tuple(round(x, 12) for x in reference_wilson(k, n)), f'{k}/{n}')

    def test_wilson_refuses_an_empty_denominator(self):
        self.assertIsNone(ev.wilson(0, 0))

    def test_exact_mcnemar_known_values_from_the_review(self):
        self.assertAlmostEqual(ev.mcnemar_p_two_sided(5, 3), 0.7265625, places=12)
        self.assertAlmostEqual(ev.mcnemar_p_two_sided(15, 1), 0.000518798828125, places=15)
        self.assertAlmostEqual(ev.mcnemar_p_two_sided(1, 0), 1.0, places=12)
        self.assertAlmostEqual(ev.mcnemar_p_two_sided(12, 0), 0.00048828125, places=12)

    def test_exact_mcnemar_matches_the_reference_and_is_symmetric(self):
        for b, c in ((0, 0), (1, 0), (5, 3), (15, 1), (37, 4), (0, 12), (9, 6)):
            value = ev.mcnemar_p_two_sided(b, c)
            self.assertAlmostEqual(value, reference_mcnemar(b, c), places=12)
            self.assertAlmostEqual(value, ev.mcnemar_p_two_sided(c, b), places=12)

    def test_paired_risk_difference_matches_raw_vector_statistics(self):
        """The reference is a list of paired differences, not the production formula."""
        for gain, loss, ties in ((5, 3, 140), (15, 1, 132), (0, 0, 60), (30, 12, 100), (1, 0, 7)):
            D = [1] * gain + [-1] * loss + [0] * ties
            n = len(D)
            mean, se, lo, hi = reference_paired_stats(D)
            out = ev.paired_risk_difference(gain, loss, n)
            self.assertAlmostEqual(out['estimate'], mean, places=12)
            self.assertAlmostEqual(out['standard_error'], se, places=12)
            self.assertAlmostEqual(out['wald_interval'][0], lo, places=12)
            self.assertAlmostEqual(out['wald_interval'][1], hi, places=12)

    def test_standard_error_halves_when_the_sample_quadruples_at_fixed_proportions(self):
        # Exactly halved only up to the n versus n-1 factor, which is why the convention is named.
        small = ev.paired_risk_difference(5, 3, 148)
        large = ev.paired_risk_difference(20, 12, 592)
        self.assertAlmostEqual(small['estimate'], large['estimate'], places=12)
        self.assertAlmostEqual(large['standard_error'] * 2 / small['standard_error'], 1.0, delta=0.01)
        self.assertIn('n-1', small['variance_convention'])

    def test_swapping_gain_and_loss_negates_the_estimate_and_reverses_the_interval(self):
        forward = ev.paired_risk_difference(9, 2, 148)
        backward = ev.paired_risk_difference(2, 9, 148)
        self.assertAlmostEqual(forward['estimate'], -backward['estimate'], places=12)
        self.assertEqual([round(v, 12) for v in forward['wald_interval']],
                         [round(-v, 12) for v in backward['wald_interval']][::-1])
        self.assertAlmostEqual(forward['standard_error'], backward['standard_error'], places=12)

    def test_impossible_and_negative_counts_are_rejected(self):
        with self.assertRaises(ValueError):
            ev.paired_risk_difference(100, 60, 148)
        with self.assertRaises(ValueError):
            ev.paired_risk_difference(-1, 3, 148)
        with self.assertRaises(ValueError):
            ev.paired_risk_difference(1, 1, 0)

    def test_all_tied_pairs_keep_honest_uncertainty(self):
        out = ev.paired_risk_difference(0, 0, 148)
        self.assertEqual(out['estimate'], 0.0)
        self.assertEqual(out['standard_error'], 0.0, 'the Wald interval genuinely degenerates here')
        self.assertTrue(out['boundary'])
        low, high = out['cp_bound_interval']
        self.assertLess(low, 0.0)
        self.assertGreater(high, 0.0)
        self.assertGreater(high - low, 0.0, 'the conservative interval must not claim zero uncertainty')

    def test_clopper_pearson_widens_when_the_confidence_level_rises(self):
        # A smaller alpha is a higher nominal confidence; the interval must widen or stay put.
        for k, n in ((0, 148), (5, 148), (37, 149), (60, 100)):
            lo95, hi95 = ev.clopper_pearson(k, n, alpha=0.05)
            lo975, hi975 = ev.clopper_pearson(k, n, alpha=0.025)
            lo99, hi99 = ev.clopper_pearson(k, n, alpha=0.01)
            with self.subTest(k=k, n=n):
                self.assertLessEqual(lo975, lo95)
                self.assertGreaterEqual(hi975, hi95)
                self.assertLessEqual(lo99, lo975)
                self.assertGreaterEqual(hi99, hi975)

    def test_the_conservative_interval_allocates_half_alpha_to_each_marginal(self):
        """The stated 95% joint coverage is a union bound over two marginals, which only works
        if each marginal is computed at alpha_total/2 = 0.025. If either component call ever
        falls back to the default 0.05, the guaranteed coverage drops to 90% and this test fails.
        """
        calls = []
        real = ev.clopper_pearson

        def recording(successes, n, alpha=0.05):
            calls.append(alpha)
            return real(successes, n, alpha)

        original = ev.clopper_pearson
        ev.clopper_pearson = recording
        try:
            out = ev.paired_risk_difference(5, 3, 148)
        finally:
            ev.clopper_pearson = original
        self.assertEqual(calls, [0.025, 0.025], f'marginal alphas were {calls}')
        self.assertEqual(out['alpha_total'], 0.05)
        self.assertEqual(out['alpha_component'], 0.025)
        self.assertAlmostEqual(out['confidence_target'], 0.95, places=12)

    def test_all_tied_conservative_interval_matches_the_closed_form(self):
        # For gain=loss=0 each marginal upper CP endpoint is 1 - tail**(1/n) with
        # tail = alpha_component/2 = 0.0125, so the contrast interval is symmetric [-u, +u].
        # This closed form is derived independently of the production bisection.
        out = ev.paired_risk_difference(0, 0, 148)
        u = 1.0 - 0.0125 ** (1.0 / 148)
        self.assertAlmostEqual(out['cp_bound_interval'][0], -u, places=12)
        self.assertAlmostEqual(out['cp_bound_interval'][1], u, places=12)
        # A component alpha restored to the 0.05 default would give u = 1 - 0.025**(1/148).
        wrong = 1.0 - 0.025 ** (1.0 / 148)
        self.assertNotAlmostEqual(out['cp_bound_interval'][1], wrong, places=8)

    def test_conservative_endpoints_match_an_independent_tail_inversion(self):
        """Reference: the textbook Clopper-Pearson endpoints from scipy's beta quantiles.

        The lower endpoint is Beta.ppf(alpha/2; k, n-k+1) and the upper endpoint is
        Beta.ppf(1-alpha/2; k+1, n-k). That is a different numerical path from the production
        bisection on binomial tail sums, so agreement is evidence about the implementation,
        not about a shared formula body.
        """
        from scipy.stats import beta

        def reference_cp(k, n, alpha):
            low = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
            high = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
            return low, high

        for gain, loss, n in ((5, 3, 148), (15, 1, 148), (0, 0, 148), (9, 2, 148)):
            out = ev.paired_risk_difference(gain, loss, n)
            lg, hg = reference_cp(gain, n, 0.025)
            ll, hl = reference_cp(loss, n, 0.025)
            with self.subTest(gain=gain, loss=loss):
                self.assertAlmostEqual(out['cp_bound_interval'][0], lg - hl, places=9)
                self.assertAlmostEqual(out['cp_bound_interval'][1], hg - ll, places=9)

    def test_swapping_gain_and_loss_reverses_the_conservative_interval(self):
        forward = ev.paired_risk_difference(9, 2, 148)
        backward = ev.paired_risk_difference(2, 9, 148)
        self.assertEqual([round(v, 12) for v in forward['cp_bound_interval']],
                         [round(-v, 12) for v in backward['cp_bound_interval']][::-1])

    def test_clopper_pearson_endpoints_bracket_the_count_and_widen_with_confidence(self):
        low, high = ev.clopper_pearson(5, 148)
        self.assertLessEqual(low, 5 / 148)
        self.assertGreaterEqual(high, 5 / 148)
        self.assertGreater(high - low, 0.0)
        self.assertEqual(ev.clopper_pearson(0, 50), (0.0, ev.clopper_pearson(0, 50)[1]))
        self.assertEqual(ev.clopper_pearson(50, 50)[1], 1.0)
        with self.assertRaises(ValueError):
            ev.clopper_pearson(51, 50)

    def test_power_matches_an_explicit_trinomial_enumeration(self):
        for n, p_gain, p_loss in ((3, 0.2, 0.05), (4, 0.1, 0.1), (3, 0.0, 0.3)):
            self.assertAlmostEqual(ev.power_exact_mcnemar_paired(n, p_gain, p_loss),
                                   reference_multinomial_power(n, p_gain, p_loss), places=10,
                                   msg=f'n={n} p=({p_gain},{p_loss})')

    def test_power_rejects_an_impossible_discordance_pair(self):
        with self.assertRaises(ValueError):
            ev.power_exact_mcnemar_paired(20, 0.7, 0.6)
        self.assertEqual(ev.power_exact_mcnemar_paired(20, 0.0, 0.0), 0.0)

    def test_power_grows_with_pairs_and_with_the_effect(self):
        self.assertGreater(ev.power_exact_mcnemar_paired(300, 0.09, 0.02),
                           ev.power_exact_mcnemar_paired(60, 0.09, 0.02))
        self.assertGreater(ev.power_exact_mcnemar_paired(148, 0.15, 0.02),
                           ev.power_exact_mcnemar_paired(148, 0.05, 0.02))

    def test_sensitivity_table_is_monotone_and_carries_its_assumptions(self):
        rows = ev.discordance_sensitivity(148, loss_rates=(0.0, 0.02, 0.05))
        self.assertEqual([r['assumed_loss_rate'] for r in rows], [0.0, 0.02, 0.05])
        reachable = [r['detectable_gain_rate'] for r in rows if r['detectable_gain_rate'] is not None]
        self.assertEqual(reachable, sorted(reachable), 'more assumed losses cannot be easier to beat')
        for row in rows:
            self.assertEqual(row['pairs'], 148)
            self.assertIn('target_power', row)
        tiny = ev.discordance_sensitivity(2, loss_rates=(0.02,))
        self.assertIsNone(tiny[0]['detectable_gain_rate'], 'two pairs cannot reach 80 per cent power')


def rec(seed, success, valid=True, condition='home', variant='diffusion', **extra):
    row = {'seed': seed, 'success': success, 'valid': valid, 'condition': condition,
           'variant': variant, 'steps': 40, 'final_dxy': 0.05, 'final_yaw_error_deg': 20.0,
           'coverage': 0.3, 'wall_s': 1.0, 'batch_size': 10}
    row.update(extra)
    return row


def cell(records, node='cell', planned=None, gate=True, verdict='PASS'):
    expected = planned if planned is not None else len(records)
    return {'run': 'fixture', 'node': node, 'directory': Path(tempfile.mkdtemp()),
            'updates': 1000, 'arm': 'd24', 'seed': 1, 'role': 'final',
            'gate': ({'verdict': verdict, 'expected': expected, 'observed': expected,
                      'valid': expected, 'successes': sum(1 for r in records if r['success'])}
                     if gate else None),
            'records': records, 'planned': planned if planned is not None else expected,
            'config': {}, 'registered_eval_cells': [node], 'state': 'COMPLETE', 'role_class': 'formal'}


class StrictPairingTests(unittest.TestCase):
    def test_a_cell_without_a_pass_gate_is_refused(self):
        with self.assertRaises(pf2.PairedDesignError) as ctx:
            pf2.require_committed(cell([rec(1, False)], gate=False))
        self.assertIn('no gate', str(ctx.exception))

    def test_a_short_cell_is_refused_even_when_its_gate_says_pass(self):
        short = cell([rec(1, False), rec(2, True)], planned=3)
        short['gate'] = {'verdict': 'PASS', 'expected': 3, 'observed': 2}
        with self.assertRaises(pf2.PairedDesignError) as ctx:
            pf2.require_committed(short)
        self.assertIn('committed 2 of 3', str(ctx.exception))

    def test_duplicate_reset_seeds_are_refused_not_silently_deduplicated(self):
        base = cell([rec(86000, True), rec(86000, False)])
        with self.assertRaises(pf2.PairedDesignError) as ctx:
            pf2.indexed(base['records'], base, 'home')
        self.assertIn('repeats reset seed', str(ctx.exception))

    def test_a_mixed_condition_cell_is_refused_not_filtered(self):
        base = cell([rec(1, True, condition='home'), rec(2, True, condition='target_x_p020')])
        with self.assertRaises(pf2.PairedDesignError) as ctx:
            pf2.indexed(base['records'], base, 'home')
        self.assertIn('mixes conditions', str(ctx.exception))

    def test_records_that_only_exist_on_one_side_break_the_paired_claim(self):
        base = cell([rec(86000, True), rec(86001, False)])
        follow = cell([rec(86000, True), rec(86002, False)], node='other')
        with self.assertRaises(pf2.PairedDesignError) as ctx:
            pf2.paired_counts(base, follow, 'home')
        self.assertIn('do not cover the same resets', str(ctx.exception))

    def test_a_valid_pairing_counts_every_cell_separately(self):
        base = cell([rec(1, True), rec(2, False), rec(3, False), rec(4, False, valid=False),
                     rec(5, True)])
        follow = cell([rec(1, True), rec(2, True), rec(3, False), rec(4, False), rec(5, False)],
                      node='b')
        summary, slim, pairs = pf2.paired_counts(base, follow, 'home')
        self.assertEqual(summary['resets_shared'], 5)
        self.assertEqual(summary['pairs_used'], 4, 'seed 4 started inside the predicate on one side')
        self.assertEqual(summary['discordant_followup_only'], 1)
        self.assertEqual(summary['discordant_baseline_only'], 1)
        self.assertEqual(summary['successes_both'], 1)
        self.assertEqual(summary['successes_neither'], 1)
        self.assertEqual(len(slim), 4)
        self.assertEqual(len(pairs), 4)

    def test_initial_success_drops_are_attributed_to_a_specific_seed_and_side(self):
        base = cell([rec(7, False, valid=False)])
        follow = cell([rec(7, False)], node='b')
        summary, _, _ = pf2.paired_counts(base, follow, 'home')
        self.assertEqual(summary['pairs_used'], 0)
        self.assertEqual(summary['pairs_dropped_for_initial_success'],
                         [{'env_seed': 7, 'baseline_valid': False, 'followup_valid': True}])

    def test_a_field_present_in_only_one_cell_yields_no_paired_claim(self):
        pairs = [(1, False, False, {'coverage': 0.4}, {})]
        self.assertEqual(pf2.diagnostics(pairs)['coverage'], {'paired_observations': 0})

    def test_secondary_diagnostics_average_the_paired_differences(self):
        pairs = [(1, False, False, {'final_dxy': 0.10}, {'final_dxy': 0.08}),
                 (2, False, False, {'final_dxy': 0.20}, {'final_dxy': 0.15})]
        out = pf2.diagnostics(pairs)['final_dxy']
        self.assertEqual(out['paired_observations'], 2)
        self.assertAlmostEqual(out['mean_difference'], -0.035, places=12)
        self.assertAlmostEqual(out['standard_error'],
                               reference_paired_stats([-0.02, -0.05])[1], places=9)
        self.assertLess(out['difference_ci_lo'], out['mean_difference'])
        self.assertIn('n-1 sample variance', out['method'])


class NodeResolutionTests(unittest.TestCase):
    """`find_node` is how PF-2 names the two cells it pairs, and N8-A made its selectors ambiguous:
    the schedule-isolation cell carries the same 1000 updates as the N6D baseline it is paired
    against, so a follow-up side hard-wired to 4000 could only ever find the N6F cell -- and a run
    whose plan happens to register two cells for one selector must not resolve to whichever the walk
    reached first."""

    def entry(self, name, plan, config=None, root=None):
        path = Path(root) / name
        for node in plan:
            (path / node['id'] / 'episodes').mkdir(parents=True)
        return {'run': name, 'path': path, 'manifest_present': True,
                'manifest': {'config': config or {'eval_count': 150}, 'plan': plan},
                'terminal': None, 'heartbeat': None, 'gated_nodes': 0,
                'role': 'registered', 'role_reason': 'fixture', 'state': 'COMPLETE'}

    def test_the_update_count_selects_the_cell_the_caller_means(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = [{'id': 'eval_h_d24_4301_u1000', 'kind': 'eval', 'arm': 'd24', 'seed': 4301,
                     'updates': 1000},
                    {'id': 'eval_i_d24_4301_u4000', 'kind': 'eval', 'arm': 'd24', 'seed': 4301,
                     'updates': 4000}]
            runs = [self.entry('n8x_b10', plan, root=tmp)]
            for updates, wanted in ((1000, 'eval_h_d24_4301_u1000'),
                                    (4000, 'eval_i_d24_4301_u4000')):
                with self.subTest(updates=updates):
                    found = pf2.find_node(runs, 'runs/n8x_b10', 'd24', 4301, updates)
                    self.assertEqual(found['node'], wanted)
                    self.assertEqual(found['updates'], updates)

    def test_two_cells_for_one_selector_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            duplicated = [{'id': 'eval_h_d24_4301_a', 'kind': 'eval', 'arm': 'd24', 'seed': 4301,
                           'updates': 1000},
                          {'id': 'eval_h_d24_4301_b', 'kind': 'eval', 'arm': 'd24', 'seed': 4301,
                           'updates': 1000}]
            with self.assertRaises(pf2.PairedDesignError) as ctx:
                pf2.find_node([self.entry('n8x_b10', duplicated, root=tmp)],
                              'runs/n8x_b10', 'd24', 4301, 1000)
            self.assertIn('registers 2 cells', str(ctx.exception))

    def test_a_selector_that_matches_nothing_says_so(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = [{'id': 'eval_h_d24_4301_u1000', 'kind': 'eval', 'arm': 'd24', 'seed': 4301,
                     'updates': 1000}]
            with self.assertRaises(pf2.PairedDesignError) as ctx:
                pf2.find_node([self.entry('n8x_b10', plan, root=tmp)],
                              'runs/n8x_b10', 'd24', 4301, 2000)
            self.assertIn('no evaluation cell', str(ctx.exception))

    def test_a_train_node_is_never_a_pairing_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = [{'id': 'train_b_d24_4301_u1000', 'kind': 'train', 'arm': 'd24', 'seed': 4301,
                     'updates': 1000},
                    {'id': 'eval_h_d24_4301_u1000', 'kind': 'eval', 'arm': 'd24', 'seed': 4301,
                     'updates': 1000}]
            found = pf2.find_node([self.entry('n8x_b10', plan, root=tmp)],
                                  'runs/n8x_b10', 'd24', 4301, 1000)
            self.assertEqual(found['node'], 'eval_h_d24_4301_u1000')


class ReportingHonestyTests(unittest.TestCase):
    def make_cell(self, **overrides):
        follow_schedule = overrides.pop('followup_schedule', None)
        base = {'baseline': {'arm': 'd24', 'seed': 4201, 'run': 'n6d_highpower_b10',
                             'node': 'eval_b_d24_4201_final', 'updates': 1000},
                'followup': {'arm': 'd24', 'seed': 4201, 'run': 'n6f_d4000_b10',
                             'node': 'eval_f_d24_4201_u4000', 'updates': 4000},
                'followup_gate': 'PASS', 'baseline_gate': 'PASS',
                'pairs': {'pairs_used': 148, 'resets_shared': 150, 'successes_both': 1,
                          'successes_neither': 139, 'discordant_baseline_only': 3,
                          'discordant_followup_only': 5,
                          'pairs_dropped_for_initial_success': []},
                'marginals': {'baseline': {'records': 150, 'valid': 148, 'successes': 4,
                                           'rate': 0.027, 'wilson_lo': 0.008, 'wilson_hi': 0.082},
                              'followup': {'records': 150, 'valid': 148, 'successes': 6,
                                           'rate': 0.04, 'wilson_lo': 0.016, 'wilson_hi': 0.094}},
                'contrast': {'mcnemar_exact_two_sided_p': 0.7265625, 'estimate': 0.0135,
                             'standard_error': 0.019, 'wald_interval': [-0.024, 0.051],
                             'cp_bound_interval': [-0.028, 0.056],
                             'precision_sensitivity': [{'assumed_loss_rate': 0.0,
                                                        'detectable_gain_rate': 0.128,
                                                        'detectable_risk_difference': 0.128,
                                                        'power_comes_from': 'gain',
                                                        'pairs': 148, 'alpha': 0.05,
                                                        'target_power': 0.8}]},
                'diagnostics': {}, 'initial_state_audit': {
                    'env_seeds_compared': 12, 'recorded_state_identical': 12, 'exceptions': [],
                    'coverage': '12 of 148 matched pairs', 'state_components_compared': [],
                    'what_this_proves': 'same task instance',
                    'what_this_does_not_prove': 'poses only, not velocity state'},
                'inference_stream': {'status': 'NOT REPLAY-VERIFIED', 'shared_env_seeds': 150,
                                     'identical_record_keys': 0,
                                     'honest_statement': 'neither correspondence nor difference shown'}}
        # The report reads the recipe projection, not the raw config, so the fixture has to carry it.
        # `updates` deliberately comes from the node: an evaluation-only run registers none in its
        # config, which is the trap recipe_of exists to avoid.
        for key, schedule in (('baseline', None), ('followup', follow_schedule)):
            base[key]['recipe'] = {'identity': f'{key}-identity', 'schedule_updates': schedule,
                                   'condition': 'home', 'eval_seed_base': 86000, 'eval_count': 150,
                                   'seeds': [4201, 4202], 'arms': ['d24'],
                                   'paired_with': 'runs/n6d_highpower_b10',
                                   'decision_rule': 'the rule text registered for this stage',
                                   'updates': base[key]['updates']}
        base.update(overrides)
        return base

    def test_the_recipe_projection_names_the_kind_from_node_updates_and_the_denominator(self):
        # Literal expectations per axis, so a change to contrast_kind cannot move the oracle with it.
        cases = [({'updates': 1000}, {'updates': 4000}, 'budget-coupled'),
                 ({'updates': 1000}, {'updates': 4000, 'schedule_updates': 1000}, 'budget-only'),
                 ({'updates': 1000}, {'updates': 1000, 'schedule_updates': 4000},
                  'schedule-isolation'),
                 ({'updates': 1000}, {'updates': 1000}, 'replication'),
                 ({'updates': 1000, 'schedule_updates': 4000},
                  {'updates': 1000, 'schedule_updates': 4000}, 'replication')]
        for base, follow, expected in cases:
            with self.subTest(base=base, follow=follow):
                self.assertEqual(pf2.contrast_kind(base, follow), expected)

    def test_recipe_of_takes_the_update_count_from_the_node_not_the_config(self):
        config = {'identity': 'n6d', 'updates': None, 'eval_count': 150}
        node = {'updates': 1000}
        recipe = pf2.recipe_of(config, node)
        self.assertEqual(recipe['updates'], 1000)
        self.assertEqual(pf2.denominator(recipe), 1000)
        stretched = pf2.recipe_of({**config, 'schedule_updates': 4000}, {'updates': 1000})
        self.assertEqual(pf2.denominator(stretched), 4000)
        self.assertEqual(pf2.denominator(pf2.recipe_of(config, {'updates': 4000})), 4000)

    def test_a_verdict_names_both_intervals_and_refuses_to_certify_a_null(self):
        text = pf2.verdict_text(self.make_cell(), provisional=False)
        self.assertIn('Wald interval', text)
        self.assertIn('Clopper-Pearson', text)
        self.assertIn('cannot certify a null', text)
        self.assertIn('assumption dependent', text)
        self.assertNotIn('Miettinen', text)
        self.assertNotIn('rules out undertraining', text)

    def test_an_omitted_registered_cell_makes_the_report_say_so(self):
        text = pf2.report([self.make_cell()], provisional=False,
                          unanalysed=['eval_f_d24_4202_u4000'], kind='budget-coupled')
        self.assertIn('eval_f_d24_4202_u4000', text)
        self.assertIn('not covered by any statement here', text)
        self.assertIn('0.9507', text, 'the schedule confound is quantified, not just named')
        self.assertIn('withdrawn', text)
        self.assertIn('NOT REPLAY-VERIFIED', text)
        self.assertIn('poses only', text)
        whole = pf2.report([self.make_cell()], provisional=False, unanalysed=[],
                           kind='budget-coupled')
        self.assertNotIn('not covered by any statement here', whole)

    def test_a_schedule_isolation_report_does_not_recite_the_budget_contrast(self):
        """The N8-A cell changed only the cosine denominator. A report that still describes a
        budget-plus-schedule intervention, withdraws the N6F decision rule and prints the follow-up
        as 4000 updates would be an instrument reading out the wrong experiment."""
        cell = self.make_cell(follow_schedule=4000)
        cell['followup'].update(run='n8a_schedule_isolated_b10', node='eval_h_d24_4201_u1000s4000',
                                updates=1000)
        cell['followup']['recipe']['updates'] = 1000
        cell['followup']['recipe']['schedule_updates'] = 4000
        cell['followup']['recipe']['identity'] = 'n8a-schedule-isolated-1000u-stretched-cosine'
        self.assertEqual(pf2.contrast_kind(cell['baseline']['recipe'], cell['followup']['recipe']),
                         'schedule-isolation')
        text = pf2.report([cell], provisional=False, unanalysed=[], kind='schedule-isolation')
        self.assertIn('stretched cosine', text)
        self.assertIn('followup 1000u/cos4000', text, 'the table must name the schedule it used')
        self.assertIn('baseline 1000u |', text)
        self.assertNotIn('0.9507', text)
        self.assertNotIn('withdrawn', text)
        self.assertNotIn('budget **plus schedule**', text)
        self.assertNotIn('eight-demo arm', text)
        self.assertIn('n8a-schedule-isolated', text)

    def test_a_replication_report_says_it_is_a_variance_estimate(self):
        cell = self.make_cell()
        cell['followup'].update(updates=1000)
        cell['followup']['recipe']['updates'] = 1000
        text = pf2.report([cell], provisional=False, unanalysed=[], kind='replication')
        self.assertIn('variance estimate', text)
        self.assertNotIn('0.9507', text)
        # the checkpoint count comes from the registered seeds, not from a literal 'two'
        self.assertIn('2 trained checkpoints per side', text)

    def test_a_provisional_run_is_labelled_in_every_cell_header(self):
        text = pf2.report([self.make_cell()], provisional=True, unanalysed=['x'],
                          kind='budget-coupled')
        self.assertIn('PROVISIONAL', text)
        self.assertIn('Provisional:', text.splitlines()[2])

    def test_every_kind_names_a_reading_and_a_limit(self):
        for kind in pf2.KIND_TITLES:
            with self.subTest(kind=kind):
                self.assertIn(kind, pf2.KIND_READS)
                self.assertIn(kind, pf2.KIND_LIMITS)
                text = pf2.report([self.make_cell()], provisional=False, unanalysed=[], kind=kind)
                self.assertIn(pf2.KIND_TITLES[kind], text)


class ProvenanceTests(unittest.TestCase):
    def entry(self, manifest, name='somewhere'):
        record = {'run': name, 'path': Path(name), 'manifest': manifest, 'manifest_present': True,
                  'terminal': None, 'heartbeat': None, 'role': 'unknown',
                  'role_reason': '', 'state': 'NO_RECEIPT'}
        record['role'], record['role_reason'] = ev.role_of(record)
        return record

    def test_a_frozen_embedded_config_wins_over_the_mutable_path(self):
        entry = self.entry({'config': {'identity': 'frozen'}, 'config_path': 'configs/x.json'})
        config, source = ev.run_config(entry)
        self.assertEqual(config['identity'], 'frozen')
        self.assertEqual(source, 'embedded manifest.config')

    def test_the_older_identity_block_is_understood(self):
        entry = self.entry({'config_path': 'configs/student.json',
                            'identity': {'config': {'identity': 'from-identity'},
                                         'code': {'a.py': 'x'}}})
        config, source = ev.run_config(entry)
        self.assertEqual(config['identity'], 'from-identity')
        self.assertEqual(source, 'embedded identity.config')
        self.assertNotEqual(ev.run_code_scope(entry), 'NO_CODE_IDENTITY')

    def test_a_mutable_path_fallback_is_announced_not_hidden(self):
        entry = self.entry({'config_path': 'configs/n6d_highpower.json'})
        config, source = ev.run_config(entry)
        self.assertTrue(source.startswith('MUTABLE PATH FALLBACK'), source)
        self.assertEqual(config.get('identity'), 'n6d-highpower-group-b-home-150ep')

    def test_a_missing_code_identity_stays_missing(self):
        self.assertEqual(ev.run_code_scope(self.entry({'config': {}})), 'NO_CODE_IDENTITY')
        distinct = {ev.run_code_scope(self.entry({'code': {'a': '1'}})),
                    ev.run_code_scope(self.entry({'code': {'a': '2'}}))}
        self.assertEqual(len(distinct), 2)

    def test_state_comes_from_the_receipt_not_from_a_hardcoded_name(self):
        running = self.entry({'plan': [{'id': 'x', 'kind': 'eval'}]}, 'n6f_d4000_b10')
        running['role'], running['role_reason'] = ev.role_of(running)
        running['heartbeat'] = {'status': 'RUNNING'}
        running['state'] = ev.execution_state(running)
        self.assertEqual(running['state'], 'RUNNING')
        self.assertFalse(ev.quotable(running))
        finished = dict(running, terminal={'status': 'COMPLETE'})
        finished['state'] = ev.execution_state(finished)
        self.assertEqual(finished['state'], 'COMPLETE')
        self.assertTrue(ev.quotable(finished))

    def test_work_without_a_manifest_is_still_read_from_its_gates(self):
        # N2 has 18 committed gates and a COMPLETE terminal but no manifest at all. Dropping it to
        # unknown would lose real evidence, which is the opposite mistake from defaulting up.
        entry = self.entry({}, 'student_campaign_n2')
        entry['manifest_present'] = False
        entry['gated_nodes'] = 18
        entry['terminal'] = {'status': 'COMPLETE'}
        role, reason = ev.role_of(entry)
        self.assertEqual(role, 'registered')
        self.assertIn('NO manifest.json', reason)
        self.assertTrue(ev.quotable(dict(entry, role=role, state='COMPLETE')))

    def test_a_directory_without_plan_or_receipt_is_unknown_not_formal(self):
        bare = self.entry({}, 'mystery_experiment')
        bare['manifest_present'] = False
        role, reason = ev.role_of(bare)
        self.assertEqual(role, 'unknown')
        self.assertIn('excluded', reason)
        self.assertFalse(ev.quotable(dict(bare, role=role, state='COMPLETE')))

    def test_a_registered_run_is_read_from_its_own_receipts(self):
        planned = self.entry({'plan': [{'id': 'eval_x', 'kind': 'eval'}]}, 'fresh_experiment')
        planned['gated_nodes'] = 1
        role, _ = ev.role_of(planned)
        self.assertEqual(role, 'registered')
        self.assertTrue(ev.quotable(dict(planned, role=role, state='COMPLETE')))
        self.assertFalse(ev.quotable(dict(planned, role=role, state='RUNNING')))

    def test_the_static_table_only_carries_facts_a_receipt_cannot_express(self):
        for name, expected in (('n6e_highpower_b10', 'failed_attempt'),
                               ('n6b_diffusion_eval', 'reference_incomplete'),
                               ('n6c_batched_eval', 'failed_attempt'),
                               ('smoke_20260905_203730_cbca78bf', 'probe'),
                               ('n6_coverage_diffusion', 'formal_partial_scope')):
            self.assertEqual(ev.role_of({'run': name, 'manifest': {}})[0], expected)

    def test_the_campaign_that_supplied_the_expert_data_is_not_disowned(self):
        role, reason = ev.role_of({'run': 'campaign_20260906_133552_3b44e6f2', 'manifest': {}})
        self.assertEqual(role, 'predecessor')
        self.assertIn('remain in use', reason)

    def test_dose_is_parsed_only_where_a_number_is_a_dose(self):
        self.assertEqual(ev.dose_of('d24'), 24)
        self.assertEqual(ev.dose_of(8), 8, 'N5 names its arms by number')
        self.assertIsNone(ev.dose_of('tgt5f'), 'the five is a target-cell count, not a dose')
        self.assertIsNone(ev.dose_of('cov13'))
        self.assertIsNone(ev.dose_of(True))
        self.assertIsNone(ev.dose_of(None))

    def test_a_label_artifact_is_reported_without_touching_the_terminal(self):
        entry = {'terminal': {'scope': 'n6b_diffusion_eval'}}
        text = pf1.label_artifact(entry, {'verdict': 'PASS'}, [rec(1, False, variant='act_a0')])
        self.assertIn('reused-runner artifact', text)
        self.assertEqual(pf1.label_artifact({'terminal': {'scope': 'n6c_batched_eval'}},
                                            {'verdict': 'PASS'}, [rec(1, False)]), '')
        self.assertIn('FAIL', pf1.label_artifact({'terminal': {}}, {'verdict': 'FAIL'},
                                                 [rec(1, False)]))

    def test_a_non_evaluation_gate_is_not_counted_as_a_disagreement(self):
        # The earliest campaign's expert_collection gate reports attempted/accepted/... and has no
        # evaluation totals at all. Calling that a mismatch makes the verifier shout at valid data.
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / 'campaign_x'
            node = run / 'expert_collection'
            node.mkdir(parents=True)
            (run / 'manifest.json').write_text(json.dumps({'plan': [
                {'id': 'expert_collection', 'kind': 'eval'}]}), encoding='utf-8')
            (node / 'gate.json').write_text(json.dumps(
                {'attempted': 40, 'accepted': 36, 'verdict': 'PASS'}), encoding='utf-8')
            entry = {'run': 'campaign_x', 'path': run, 'manifest': json.loads(
                (run / 'manifest.json').read_text(encoding='utf-8')),
                'manifest_present': True, 'terminal': None, 'heartbeat': None,
                'gated_nodes': 1, 'role': 'registered', 'role_reason': '', 'state': 'COMPLETE'}
            row = {'kind': 'eval', 'run': 'campaign_x', 'node': 'expert_collection'}
            payload = pf1.verification([entry], [row], False)
            self.assertEqual(payload['nodes_with_mismatch'], [])
            self.assertEqual(payload['nodes_not_comparable'][0]['reason'],
                             'gate carries a different schema')
            self.assertEqual(payload['nodes_compared'], 0)

    def test_reset_uniqueness_is_judged_per_condition_not_per_node(self):
        # A seven-condition cell revisits each seed by design. Requiring one seed per node would
        # have flagged all of N6A as corrupt.
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / 'n6_multi'
            node = run / 'eval_a_multi_final'
            (node / 'episodes').mkdir(parents=True)
            for index, condition in enumerate(('home', 'target_x_p020', 'object_y_m020')):
                (node / 'episodes' / f'k{index}.json').write_text(json.dumps(
                    {'seed': 82040, 'condition': condition, 'valid': True, 'success': False,
                     'key': f'k{index}'}), encoding='utf-8')
            (node / 'traces').mkdir()
            for index in range(3):
                (node / 'traces' / f'k{index}_t.npz').write_bytes(b'x')
            (node / 'gate.json').write_text(json.dumps(
                {'expected': 3, 'observed': 3, 'valid': 3, 'successes': 0, 'verdict': 'PASS'}),
                encoding='utf-8')
            entry = {'run': 'n6_multi', 'path': run, 'manifest': {'plan': [
                {'id': 'eval_a_multi_final', 'kind': 'eval'}]}, 'manifest_present': True,
                'terminal': None, 'heartbeat': None, 'gated_nodes': 1, 'role': 'registered',
                'role_reason': '', 'state': 'COMPLETE'}
            payload = pf1.verification([entry], [{'kind': 'eval', 'run': 'n6_multi',
                                                 'node': 'eval_a_multi_final'}], False)
            self.assertEqual(payload['nodes_with_mismatch'], [])
            check = payload['checks'][0]
            self.assertEqual(check['conditions_in_node'], 3)
            self.assertEqual(check['reset_slots'], 3)
            self.assertTrue(check['no_duplicate_reset_slot'])

    def test_a_multi_policy_legacy_cell_is_valid_and_its_duplicate_slot_is_not(self):
        # Older cells ran four policies on one reset: 240 records over 20 resets is healthy there,
        # while a repeated (policy, condition, reset, repeat) slot is not.
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / 'campaign_legacy'
            node = run / 'baseline'
            (node / 'episodes').mkdir(parents=True)
            (node / 'traces').mkdir()
            slot = 0
            for variant in ('diffusion', 'act_a0', 'act_a2', 'act_step1'):
                for repeat in (0, 1):
                    for seed in (31007, 31011):
                        (node / 'episodes' / f'k{slot}.json').write_text(json.dumps(
                            {'seed': seed, 'condition': 'home', 'repeat': repeat,
                             'variant': variant, 'valid': True, 'success': False,
                             'key': f'k{slot}'}), encoding='utf-8')
                        (node / 'traces' / f'k{slot}_t.npz').write_bytes(b'x')
                        slot += 1
            (node / 'gate.json').write_text(json.dumps(
                {'expected': slot, 'observed': slot, 'valid': slot, 'successes': 0,
                 'verdict': 'PASS'}), encoding='utf-8')
            entry = {'run': 'campaign_legacy', 'path': run, 'manifest': {'plan': [
                {'id': 'baseline', 'kind': 'eval'}]}, 'manifest_present': True, 'terminal': None,
                'heartbeat': None, 'gated_nodes': 1, 'role': 'predecessor', 'role_reason': '',
                'state': 'COMPLETE'}
            row = [{'kind': 'eval', 'run': 'campaign_legacy', 'node': 'baseline'}]
            payload = pf1.verification([entry], row, False)
            self.assertEqual(payload['nodes_with_mismatch'], [])
            self.assertEqual(payload['checks'][0]['reset_slots'], 16)
            self.assertEqual(payload['checks'][0]['policies_in_node'], 4)

            duplicate = json.loads((node / 'episodes' / 'k0.json').read_text(encoding='utf-8'))
            (node / 'episodes' / 'k999.json').write_text(json.dumps(dict(duplicate, key='k999')),
                                                          encoding='utf-8')
            (node / 'traces' / 'k999_t.npz').write_bytes(b'x')
            (node / 'gate.json').write_text(json.dumps(
                {'expected': 17, 'observed': 17, 'valid': 17, 'successes': 0,
                 'verdict': 'PASS'}), encoding='utf-8')
            after = pf1.verification([entry], row, False)
            self.assertEqual(len(after['nodes_with_mismatch']), 1)
            self.assertIn('no_duplicate_reset_slot',
                          after['nodes_with_mismatch'][0]['failed_checks'])

    def test_a_real_total_disagreement_is_still_a_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / 'n6_lie'
            node = run / 'eval_b_d8_4201_final'
            (node / 'episodes').mkdir(parents=True)
            for index in range(3):
                (node / 'episodes' / f'k{index}.json').write_text(json.dumps(
                    {'seed': 86000 + index, 'condition': 'home', 'valid': True,
                     'success': index == 0, 'key': f'k{index}'}), encoding='utf-8')
            (node / 'traces').mkdir()
            for index in range(3):
                (node / 'traces' / f'k{index}_t.npz').write_bytes(b'x')
            (node / 'gate.json').write_text(json.dumps(
                {'expected': 3, 'observed': 3, 'valid': 3, 'successes': 9, 'verdict': 'PASS'}),
                encoding='utf-8')
            entry = {'run': 'n6_lie', 'path': run, 'manifest': {'plan': [
                {'id': 'eval_b_d8_4201_final', 'kind': 'eval'}]}, 'manifest_present': True,
                'terminal': None, 'heartbeat': None, 'gated_nodes': 1, 'role': 'registered',
                'role_reason': '', 'state': 'COMPLETE'}
            payload = pf1.verification([entry], [{'kind': 'eval', 'run': 'n6_lie',
                                                 'node': 'eval_b_d8_4201_final'}], False)
            self.assertEqual(len(payload['nodes_with_mismatch']), 1)
            self.assertIn('successes', json.dumps(payload['nodes_with_mismatch']))

    def test_a_published_package_is_not_silently_rewritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'post_n6f_final_v2_20260920'
            ev.prepare_out_dir(folder, allow_existing=False, stage='pf1')
            (folder / 'EVIDENCE_LEDGER.csv').write_text('x', encoding='utf-8')
            with self.assertRaises(SystemExit):
                ev.prepare_out_dir(folder, allow_existing=False, stage='pf1')
            self.assertEqual(ev.prepare_out_dir(folder, allow_existing=True, stage='pf1'), folder)

    def test_stages_do_not_block_each_other_in_one_package(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = ev.stage_directory('pf1', None, str(root / 'pkg'))
            ev.prepare_out_dir(first, allow_existing=False, stage='pf1')
            (first / 'EVIDENCE_LEDGER.csv').write_text('x', encoding='utf-8')
            second = ev.stage_directory('pf2', None, str(root / 'pkg'))
            self.assertIsNotNone(ev.prepare_out_dir(second, allow_existing=False, stage='pf2'))
            self.assertEqual(first.name, 'pf1')
            self.assertEqual(second.name, 'pf2')


def make_trace(folder, seed=86000, hit_at=None, steps=6, block_start=(0.30, -0.03),
               recorded_success=None, stored_dxy=None, tail_states=0, action_value=0.0):
    states = steps + 1 + tail_states
    target = np.zeros((states, 2))
    block = np.tile(np.array(block_start), (states, 1)).astype('float64')
    for index in range(1, states):
        block[index] = (block_start[0] - 0.01 * index, block_start[1] + 0.01 * index)
    yaw = np.full(states, -0.5)
    if hit_at is not None:
        for index in range(max(hit_at, 1), states):
            block[index] = target[index]
            yaw[index] = 0.05
    dxy = np.linalg.norm(block - target, axis=1)
    if stored_dxy is not None:
        dxy = stored_dxy.copy()
    pack = {'block_xy': block, 'target_xy': target, 'block_yaw': yaw,
            'target_yaw': np.zeros(states), 'ee_xy': np.tile([0.15, 0.0], (states, 1)),
            'dxy': dxy, 'yaw_error_deg': np.abs(np.degrees(yaw)),
            'coverage': np.linspace(0.0, 0.4, states), 't': np.arange(states) * 0.1,
            'action_xy': np.full((states - 1, 2), action_value, dtype='float32')}
    key = 'k%06d' % seed
    (folder / 'traces').mkdir(parents=True, exist_ok=True)
    np.savez(folder / 'traces' / f'{key}_x.npz', **pack)
    hit_index = hit_at if hit_at is not None else states + 1
    success = hit_index <= steps
    return {'seed': seed, 'steps': steps,
            'success': success if recorded_success is None else recorded_success,
            'initial_success': False, 'valid': True, 'timeout': not success,
            'condition': 'home', 'variant': 'diffusion', 'batch_size': 10,
            'final_dxy': float(dxy[steps]), 'final_dx': float(block[steps][0] - target[steps][0]),
            'final_dy': float(block[steps][1] - target[steps][1]),
            'final_yaw_error_deg': float(pack['yaw_error_deg'][steps]),
            'coverage': float(pack['coverage'][steps]), 'trace': f'traces/{key}_x.npz'}


class TraceAuditTests(unittest.TestCase):
    def audit(self, **kwargs):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            record = make_trace(folder, **kwargs)
            return pf3.audit_record(folder, record, max_steps=kwargs.get('steps', 6))

    def test_a_consistent_episode_passes(self):
        self.assertEqual(self.audit(), [])

    def test_a_recorded_success_the_arrays_do_not_support_is_caught(self):
        self.assertTrue(any('success' in f for f in self.audit(recorded_success=True)))

    def test_a_hit_that_should_have_ended_the_episode_is_caught(self):
        self.assertTrue(any('first satisfied at step 3' in f for f in self.audit(hit_at=3, steps=6)))

    def test_a_stale_dxy_array_that_disagrees_with_geometry_is_caught(self):
        good = float(np.linalg.norm(np.array([0.30, -0.03]) - np.array([0.25, 0.0])))
        self.assertTrue(any('geometry' in f for f in self.audit(stored_dxy=np.full(7, good))))

    def test_extra_states_beyond_the_recorded_step_count_are_caught(self):
        self.assertTrue(any('states for' in f for f in self.audit(tail_states=2)))

    def test_an_action_that_is_not_a_finite_two_vector_is_caught(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            record = make_trace(folder)
            path = folder / 'traces' / Path(record['trace']).name
            with np.load(path) as pack:
                arrays = {k: pack[k] for k in pack.files}
            arrays['action_xy'] = np.full((record['steps'], 6), 0.1, dtype='float32')
            np.savez(path, **arrays)
            failures = pf3.audit_record(folder, record, max_steps=record['steps'])
            self.assertTrue(any('columns' in f for f in failures), failures)

    def test_a_large_physical_action_is_reported_not_rejected(self):
        """The action is an absolute planar target in metres. Nothing registers a [-1,1] bound."""
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            record = make_trace(folder, action_value=1.4)
            failures = pf3.audit_record(folder, record, max_steps=record['steps'])
            self.assertEqual([f for f in failures if 'action' in f], [])
            span = pf3.action_range(folder, record)
            self.assertEqual(span['min'], [1.4, 1.4])
            self.assertTrue(span['finite'])
            self.assertIn('no registered bound', span['contract'])

    def test_a_missing_trace_is_reported_rather_than_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            record = make_trace(folder)
            (folder / 'traces' / Path(record['trace']).name).unlink()
            failures = pf3.audit_record(folder, record, max_steps=record['steps'])
            self.assertEqual(len(failures), 1)
            self.assertIn('trace file absent', failures[0])

    def test_the_yaw_helper_matches_the_registered_predicate(self):
        self.assertAlmostEqual(pf3.yaw_error(-0.5, 0.0), math.degrees(0.5), places=9)
        wrapped = pf3.yaw_error(3.13, -3.13)
        self.assertLess(wrapped, 2.0)
        self.assertNotAlmostEqual(wrapped, math.degrees(6.26), places=3)

    def test_coverage_is_reported_as_sampled_or_full(self):
        summary = {'generated': '', 'nodes_audited': 2,
                   'records_audited': 8, 'nodes_with_array_or_predicate_disagreement': [],
                   'nodes_whose_recorded_batch_field_is_not_constant': [],
                   'nodes_with_missing_checkpoint': [], 'checkpoint_hash_mismatches': [],
                   'checkpoint_hashing_performed': False,
                   'nodes_with_label_conflict': [], 'timing_note': 'x',
                   'coverage': {'nodes': 2, 'records_committed': 300, 'records_audited': 8,
                                'fully_audited_nodes': 0, 'sampled_nodes': 2}}
        rows = [{'run': 'r', 'node': 'n', 'records_audited': 4, 'records_committed': 150,
                 'audit_coverage': 'sampled', 'distinct_batched_wall_s': 1,
                 'sum_of_record_wall_s': 4, 'node_wall_s_from_elapsed': 1,
                 'array_and_predicate_failures': [], 'label_conflict': False}]
        text = pf3.narrative(rows, summary)
        self.assertIn('8 of 300', text)
        self.assertIn('sampled', text)
        self.assertIn('not proof that the policy', text.replace('\\', ''))


class FrozenDesignTests(unittest.TestCase):
    def test_the_matrix_is_eight_same_update_plus_four_budget_mismatched(self):
        rows = pf4.design()
        self.assertEqual(len(rows), 12)
        same = [r for r in rows if r['family'] == 'same_update']
        mismatched = [r for r in rows if r['family'] == 'budget_mismatched']
        self.assertEqual(len(same), 8)
        self.assertEqual(len(mismatched), 4)
        self.assertEqual({r['dose_demos'] for r in mismatched}, {24})
        for row in same:
            self.assertEqual(row['diffusion_updates'], 1000)
            self.assertEqual(row['act_updates'], 1000)
        for row in mismatched:
            self.assertIn('MISMATCHED', row['budget_match'])
        self.assertEqual(len({(r['act_cell'], r['diffusion_cell']) for r in rows}), 12,
                         'no comparison may be duplicated or dropped')

    def setUp(self):
        # These tests describe the matrix content. The guard that refuses to freeze once N7 has
        # outcomes is tested separately, so the content tests state their own clean world.
        self._evidence = pf4.n7_outcome_evidence
        pf4.n7_outcome_evidence = lambda: {'n7_run_directory_exists': False,
                                           'n7_node_directories': [], 'n7_episode_records_present': 0}

    def tearDown(self):
        pf4.n7_outcome_evidence = self._evidence

    def test_the_frozen_payload_states_the_pairing_rule_and_the_untouchable_limits(self):
        payload = pf4.freeze_payload()
        self.assertIn('not on the optimizer seed', payload['pairing_rule'])
        self.assertEqual(payload['matching_window']['reset_seeds'], '86000-86149')
        self.assertIn('runs/n7_act_paired', payload['matching_window']['shared_by'])
        self.assertIn('never pooled', payload['sensitivity_only']['rule'])
        self.assertEqual(payload['sensitivity_only']['run'], 'runs/n6e_highpower_b11')
        self.assertGreaterEqual(len(payload['limitations_written_before_results']), 4)
        self.assertIn('before N7 outcomes existed', payload['multiplicity']['provenance'])
        self.assertEqual(payload['comparisons'], pf4.design())

    def test_freezing_records_that_no_outcome_existed_and_survives_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            original, ev.ROOT = ev.ROOT, Path(tmp)
            try:
                payload = pf4.freeze_payload()
            finally:
                ev.ROOT = original
            self.assertEqual(payload['outcome_evidence_at_freeze']['n7_episode_records_present'], 0)
            payload['content_sha256'] = pf4.self_hash(payload)
            path = Path(tmp) / pf4.MATRIX_NAME
            path.write_text(json.dumps(payload), encoding='utf-8')
            self.assertEqual(pf4.load_frozen(path)['frozen_at'], payload['frozen_at'])
            tampered = json.loads(path.read_text(encoding='utf-8'))
            tampered['multiplicity']['method'] = 'no correction'
            path.write_text(json.dumps(tampered), encoding='utf-8')
            with self.assertRaises(SystemExit) as ctx:
                pf4.load_frozen(path)
            self.assertIn('changed after it was frozen', str(ctx.exception))

    def test_a_real_matrix_label_resolves_by_the_fields_not_by_token_positions(self):
        """The first real PF-4 analysis crashed: labels are 'runs/<dir>/<node>', and parsing the node
        by position gave 'g' where an optimizer seed was expected. The design already registers arm,
        seed and update count, so nothing should be inferred from the string."""
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / 'n7_act_paired'
            node = 'eval_g_d8_3101_final'
            (run / node / 'episodes').mkdir(parents=True)
            entry = {'run': 'n7_act_paired', 'path': run, 'manifest_present': True,
                     'manifest': {'config': {'eval_count': 150},
                                  'plan': [{'id': node, 'kind': 'eval', 'arm': 'd8',
                                            'seed': 3101, 'updates': 1000}]},
                     'terminal': None, 'heartbeat': None, 'gated_nodes': 0,
                     'role': 'registered', 'role_reason': 'fixture', 'state': 'COMPLETE'}
            spec = next(r for r in pf4.design() if r['act_cell'].endswith(node))
            found = pf4.resolve_cell([entry], spec['act_cell'], spec['arm'],
                                     spec['act_optimizer_seed'], spec['act_updates'])
            self.assertIsNotNone(found, 'the frozen design must name cells its own labels resolve to')
            self.assertEqual(found['node'], node)
            self.assertEqual(found['label'], spec['act_cell'])
            # the old positional parse: token 3 of the node is the seed, token 3 of the whole label
            # after a first-slash split is not, and that is what the fix must be sensitive to.
            wrong_run, wrong_node = spec['act_cell'].split('/', 1)
            self.assertEqual(wrong_run, 'runs')
            self.assertFalse(wrong_node.split('_')[3].isdigit())
            for arm, seed, updates in (('d9', 3101, 1000), ('d8', 9999, 1000), ('d8', 3101, 4000)):
                with self.subTest(arm=arm, seed=seed, updates=updates):
                    self.assertIsNone(pf4.resolve_cell([entry], spec['act_cell'], arm, seed, updates))

    def test_every_frozen_label_is_run_qualified_and_agrees_with_its_own_fields(self):
        """Kept cheap on purpose: this checks the shape the resolver depends on without walking the
        campaign, while the test above proves resolution itself."""
        for spec in pf4.design():
            for field in ('act_cell', 'diffusion_cell'):
                label = spec[field]
                self.assertTrue(label.count('/') >= 2, f'{field}={label} is not run-qualified')
                run_name, node = label.rsplit('/', 1)
                self.assertTrue(run_name.startswith('runs/'), label)
                self.assertIn(spec['arm'], node, f'{field}={label} does not name arm {spec["arm"]}')
                self.assertIn(str(spec['act_optimizer_seed'] if field == 'act_cell'
                                else spec['diffusion_optimizer_seed']), node, label)

    def test_the_n8b_family_is_a_cross_seed_design_with_its_own_column_names(self):
        """N8-B pairs each new optimizer seed against the committed ones on matched resets. The
        sides are not ACT and Diffusion, so the columns must not pretend they are, and the within-seed
        budget difference must stay in PF-2 rather than be tested twice under two corrections."""
        spec = pf4.FAMILIES['n8b']
        rows = spec['design']()
        self.assertEqual(len(rows), 16)
        self.assertEqual({r['family'] for r in rows}, set(spec['holm']))
        for family, size in spec['holm'].items():
            self.assertEqual(len([r for r in rows if r['family'] == family]), size)
        self.assertEqual({r['arm'] for r in rows}, {'d24'})
        self.assertEqual(spec['sides'], ('replicate', 'committed'))
        for row in rows:
            self.assertNotEqual(row['replicate_optimizer_seed'], row['committed_optimizer_seed'])
            self.assertEqual(row['replicate_updates'], row['committed_updates'],
                             'every N8-B comparison holds the training length fixed')
            self.assertTrue(row['replicate_cell'].startswith('runs/n8b_replicate_'))
            self.assertIn('eval_i_', row['replicate_cell'])
            for side in spec['sides']:
                self.assertIn(f'{side}_cell', row)
                self.assertIn(f'{side}_optimizer_seed', row)
        self.assertIn('PF-2', ' '.join(spec['held_elsewhere']))

    def test_freezing_n8b_refuses_once_a_new_run_has_records(self):
        original = pf4.n8b_outcome_evidence
        pf4.n8b_outcome_evidence = lambda: {'records_present': 7,
                                            'replicate_1000u_episode_records_present': 7,
                                            'replicate_4000u_episode_records_present': 0}
        try:
            with self.assertRaises(SystemExit) as ctx:
                pf4.freeze_payload('n8b')
        finally:
            pf4.n8b_outcome_evidence = original
        self.assertIn('already holds 7 outcome records', str(ctx.exception))

    def test_the_n8b_payload_states_its_own_pairing_and_survives_tampering(self):
        original = pf4.n8b_outcome_evidence
        pf4.n8b_outcome_evidence = lambda: {'records_present': 0,
                                            'replicate_1000u_run_directory_exists': False,
                                            'replicate_1000u_node_directories': [],
                                            'replicate_1000u_episode_records_present': 0,
                                            'replicate_4000u_run_directory_exists': False,
                                            'replicate_4000u_node_directories': [],
                                            'replicate_4000u_episode_records_present': 0}
        try:
            payload = pf4.freeze_payload('n8b')
        finally:
            pf4.n8b_outcome_evidence = original
        self.assertEqual(payload['schema'], 'n8b-contrast-matrix-v1')
        self.assertIn('4301-4304', payload['pairing_rule'])
        self.assertEqual(payload['multiplicity']['new_1000_vs_n6d_1000_family'], 8)
        self.assertEqual(payload['comparisons'], pf4.n8b_design())
        self.assertGreaterEqual(len(payload['limitations_written_before_results']), 4)
        payload['content_sha256'] = pf4.self_hash(payload)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / pf4.FAMILIES['n8b']['matrix']
            path.write_text(json.dumps(payload), encoding='utf-8')
            self.assertEqual(pf4.load_frozen(path)['schema'], 'n8b-contrast-matrix-v1')
            tampered = json.loads(path.read_text(encoding='utf-8'))
            tampered['multiplicity']['new_4000_vs_n6f_4000_family'] = 1
            path.write_text(json.dumps(tampered), encoding='utf-8')
            with self.assertRaises(SystemExit) as ctx:
                pf4.load_frozen(path)
            self.assertIn('changed after it was frozen', str(ctx.exception))

    def test_a_matrix_cannot_be_analysed_through_another_family(self):
        """Otherwise the N7 published numbers could be re-labelled as an N8-B reading, or an N8-B
        matrix silently resolved against act_/diffusion_ column names."""
        n7 = {'schema': 'n7-contrast-matrix-v1', 'comparisons': []}
        n8b = {'schema': 'n8b-contrast-matrix-v1', 'comparisons': []}
        for matrix, family in ((n7, 'n8b'), (n8b, 'n7')):
            with self.subTest(family=family):
                with self.assertRaises(SystemExit) as ctx:
                    pf4.analyse(matrix, 0, family)
                self.assertIn('expects schema', str(ctx.exception))

    def test_the_n7_column_names_are_pinned_so_the_published_csv_cannot_drift(self):
        """The generalized renderer must still emit exactly the headers the published N7 package
        carries; a rename here would silently make v4 unreproducible."""
        sides = pf4.FAMILIES['n7']['sides']
        row = pf4.compare({'label': 'a', 'complete': False, 'updates': 1000},
                          {'label': 'b', 'complete': False, 'updates': 1000},
                          {'family': 'f', 'dose_demos': 24, 'arm': 'd24', 'budget_match': 'x'},
                          sides)
        self.assertEqual(list(row), ['family', 'dose_demos', 'arm', 'act_cell', 'diffusion_cell',
                                     'act_updates', 'diffusion_updates', 'budget_match', 'status'])

    def test_the_n8b_labels_are_the_ones_the_runner_will_actually_write(self):
        """PF-4's design and N8's node naming live in different files.

        If they ever disagree, none of this fails at freeze time: every comparison silently comes back
        INCOMPLETE CELL only after roughly twenty GPU hours have produced cells under another name.
        So the frozen labels are checked against the plan the runner itself would register.
        """
        import n6f_train_eval as n6f
        planned = set()
        for config, run in (('configs/n8b_replicate_1000u.json', pf4.N8B_1000),
                            ('configs/n8b_replicate_4000u.json', pf4.N8B_4000)):
            c = n6f.validate(ev.read_json(ROOT / config))
            for node in n6f.plan(c):
                if node['kind'] == 'eval':
                    planned.add(f"{run}/{node['id']}")
        named = {row['replicate_cell'] for row in pf4.n8b_design()}
        self.assertEqual(named, planned, 'the frozen design must name the cells N8-B will write')
        self.assertEqual(len(named), 8)
        runs = ev.load_runs()
        for row in pf4.n8b_design():
            found = pf4.resolve_cell(runs, row['committed_cell'], row['arm'],
                                     row['committed_optimizer_seed'], row['committed_updates'])
            self.assertIsNotNone(found, f"the committed side {row['committed_cell']} does not exist")

    def test_a_partial_matrix_is_refused_in_final_mode_and_writes_nothing(self):
        """Publishing the comparisons that happen to be ready is how a family of eight becomes a
        family of three, and the Holm correction silently narrows with it."""
        complete = {'family': 'new_4000_vs_n6f_4000', 'dose_demos': 24, 'arm': 'd24',
                    'replicate_cell': 'runs/n8b_replicate_4000u_b10/eval_i_d24_4302_r4000',
                    'committed_cell': 'runs/n6f_d4000_b10/eval_f_d24_4201_u4000',
                    'replicate_updates': 4000, 'committed_updates': 4000,
                    'budget_match': 'equal 4000-update training and schedule, different seed',
                    'status': 'ok', 'resets_shared': 150, 'states_matched': 148,
                    'states_not_matched': 0, 'dropped_for_initial_success_or_missing_trace': 2,
                    'both_succeed': 6, 'both_fail': 110, 'discordant_replicate_only': 18,
                    'discordant_committed_only': 14, 'replicate_successes': 24,
                    'committed_successes': 20, 'risk_difference_replicate_minus_committed': 0.027,
                    'wald_interval': [-0.01, 0.064], 'cp_bound_interval': [-0.03, 0.085],
                    'mcnemar_exact_p': 0.5906, 'holm_adjusted_p': 0.5906,
                    'example_unmatched': []}
        rows = [{'family': 'new_1000_vs_n6d_1000', 'dose_demos': 24, 'arm': 'd24',
                 'replicate_cell': 'runs/n8b_replicate_1000u_b10/eval_i_d24_4301_r1000',
                 'committed_cell': 'runs/n6d_highpower_b10/eval_b_d24_4201_final',
                 'replicate_updates': 1000, 'committed_updates': 1000,
                 'budget_match': 'x', 'status': 'INCOMPLETE CELL'}, complete]
        analyse, frozen = pf4.analyse, pf4.load_frozen
        pf4.analyse = lambda matrix, limit, family='n7': (rows, {'cells': {}, 'family': family})
        pf4.load_frozen = lambda path: {'frozen_at': 'x', 'status': 'x', 'comparisons': [],
                                        'outcome_evidence_at_freeze': {'records_present': 0},
                                        'pairing_rule': 'x', 'matching_window': {'condition': 'home',
                                        'reset_seeds': '86000-86149', 'shared_by': []},
                                        'multiplicity': {'method': 'x', 'provenance': 'x'},
                                        'sensitivity_only': {'run': 'x', 'window': 'x', 'rule': 'x'},
                                        'limitations_written_before_results': [],
                                        'content_sha256': 'deadbeef'}
        try:
            with tempfile.TemporaryDirectory() as tmp:
                package = Path(tmp) / 'pkg'
                (package / 'pf4').mkdir(parents=True)
                with self.assertRaises(SystemExit) as ctx:
                    pf4.main(['--analyze', '--family', 'n8b', '--package', str(package)])
                self.assertIn('analysed whole or not at all', str(ctx.exception))
                self.assertEqual([p.name for p in (package / 'pf4').iterdir()], [],
                                 'the refusal must not leave a half package behind')
                code = pf4.main(['--analyze', '--family', 'n8b', '--package', str(package),
                                 '--allow-partial'])
                self.assertEqual(code, 0)
                rehearsal = pf4.ev.ROOT / '.runtime/pf4_n8b_partial'
                text = (rehearsal / 'N8B_MATCHED_REPORT.md').read_text(encoding='utf-8')
                self.assertIn('Provisional', text)
                self.assertIn('1 of 2 declared comparisons', text)
        finally:
            pf4.analyse, pf4.load_frozen = analyse, frozen
            shutil.rmtree(pf4.ev.ROOT / '.runtime/pf4_n8b_partial', ignore_errors=True)

    def test_a_pre_existing_n7_outcome_blocks_the_freeze(self):
        original = pf4.n7_outcome_evidence
        pf4.n7_outcome_evidence = lambda: {'n7_run_directory_exists': True,
                                           'n7_node_directories': ['eval_g_d8_3101_final'],
                                           'n7_episode_records_present': 37}
        try:
            with self.assertRaises(SystemExit) as ctx:
                pf4.freeze_payload()
        finally:
            pf4.n7_outcome_evidence = original
        self.assertIn('post-hoc design', str(ctx.exception))

    def test_comparison_matches_on_state_and_reports_mismatched_states(self):
        left = {'label': 'a', 'complete': True, 'updates': 1000, 'budget_match': 'equal',
                'states': {1: {'state': {'block_xy': np.array([0.3, -0.03])}, 'success': True,
                               'valid': True},
                           2: {'state': {'block_xy': np.array([0.3, -0.03])}, 'success': False,
                               'valid': True}}}
        right = {'label': 'b', 'complete': True, 'updates': 1000, 'budget_match': 'equal',
                 'states': {1: {'state': {'block_xy': np.array([0.3, -0.03])}, 'success': False,
                                'valid': True},
                            2: {'state': {'block_xy': np.array([0.9, 0.9])}, 'success': True,
                                'valid': True}}}
        spec = {'family': 'same_update', 'dose_demos': 8, 'arm': 'd8',
                'budget_match': 'equal 1000-update training'}
        row = pf4.compare(left, right, spec)
        self.assertEqual(row['states_matched'], 1, 'the second pair has different initial states')
        self.assertEqual(row['states_not_matched'], 1)
        self.assertEqual(row['discordant_act_only'], 1)
        self.assertEqual(row['discordant_diffusion_only'], 0)
        self.assertAlmostEqual(row['risk_difference_act_minus_diffusion'], 1.0)
        self.assertEqual(row['exact_p' if 'exact_p' in row else 'mcnemar_exact_p'], 1.0)

    def test_an_incomplete_cell_is_never_silently_compared(self):
        spec = {'family': 'same_update', 'dose_demos': 8, 'arm': 'd8',
                'budget_match': 'x'}
        row = pf4.compare({'label': 'a', 'complete': False, 'states': {}, 'updates': 1000,
                           'budget_match': 'x'},
                          {'label': 'b', 'complete': True, 'states': {}, 'updates': 1000,
                           'budget_match': 'x'}, spec)
        self.assertEqual(row['status'], 'INCOMPLETE CELL')
        self.assertNotIn('risk_difference_act_minus_diffusion', row)

    def test_holm_is_monotone_and_capped(self):
        rows = [{'family': 'same_update', 'mcnemar_exact_p': p} for p in (0.001, 0.02, 0.04, 0.5)]
        pf4.holm(rows)
        adjusted = [r['holm_adjusted_p'] for r in rows]
        self.assertEqual(adjusted[0], 4 * 0.001, 'Holm multiplies the smallest p by the full family')
        self.assertTrue(all(adjusted[i] <= adjusted[i + 1] for i in range(3)), adjusted)
        self.assertTrue(all(a <= 1.0 for a in adjusted), adjusted)

    def test_budget_match_comes_from_the_frozen_spec_not_the_cached_cell(self):
        """The same N7 ACT cell appears in both families. It is cached the first time it is
        prepared -- under the same_update label -- so if the budget column read the cached cell
        instead of the frozen spec, every budget_mismatched row would be mislabelled as
        'equal 1000-update training' even though the Diffusion side trained 4000 updates.
        """
        spec = {'family': 'budget_mismatched', 'dose_demos': 24, 'arm': 'd24',
                'budget_match': 'MISMATCHED: 1000 against 4000 updates and a different cosine '
                                'denominator'}
        state = {1: {'state': {'block_xy': np.array([0.3, -0.03])}, 'success': True, 'valid': True}}
        left = {'label': 'runs/n7_act_paired/eval_g_d24_3101_final', 'complete': True,
                'updates': 1000, 'budget_match': 'equal 1000-update training', 'states': state}
        right = {'label': 'runs/n6f_d4000_b10/eval_f_d24_4201_u4000', 'complete': True,
                 'updates': 4000,
                 'budget_match': 'MISMATCHED: 1000 against 4000 updates and a different cosine '
                                 'denominator',
                 'states': {1: {'state': {'block_xy': np.array([0.3, -0.03])}, 'success': False,
                                'valid': True}}}
        row = pf4.compare(left, right, spec)
        self.assertEqual(row['family'], 'budget_mismatched')
        self.assertEqual(row['budget_match'], spec['budget_match'])
        self.assertEqual(row['act_updates'], 1000)
        self.assertEqual(row['diffusion_updates'], 4000)


class PowerInterfaceRegressionTests(unittest.TestCase):
    """E1 defect 1 regression: a positional loss rate once landed in target_power, and the report
    still printed 'target power 0.8' above a table computed for 0.02. These lock in the keyword-only
    API, the independently computed binomial-tail fixtures, metadata-driven prose, and the rule that
    the primary numbers do not move when the power interface is repaired."""

    def test_positional_target_power_is_refused(self):
        with self.assertRaises(TypeError):
            ev.discordance_sensitivity(148, 0.02027027027027027)
        with self.assertRaises(TypeError):
            ev.discordance_sensitivity(148, 0.8, 0.05, (0.0,))

    def test_independent_zero_loss_fixtures(self):
        # From the N8 closure review: at n=148 with zero losses, exact McNemar rejection at
        # alpha=0.05 needs six or more gains; a gain rate of 0.015 then has power 0.0248543633990,
        # and the first 0.001-grid gain rate to reach 0.8 is 0.053.
        self.assertAlmostEqual(ev.power_exact_mcnemar_paired(148, 0.015, 0.0, 0.05),
                               0.0248543633990, places=9)
        rows = ev.discordance_sensitivity(148, target_power=0.8, alpha=0.05, loss_rates=(0.0,))
        self.assertEqual(rows[0]['detectable_gain_rate'], 0.053)
        self.assertEqual(rows[0]['target_power'], 0.8)
        self.assertEqual(rows[0]['alpha'], 0.05)
        self.assertAlmostEqual(ev.power_exact_mcnemar_paired(148, 0.053, 0.0, 0.05),
                               0.8015338440711, places=9)

    def test_the_real_analyse_to_report_path_carries_the_declared_power(self):
        # Three baseline wins, five follow-up wins, one shared success over 150 seeds:
        # exact two-sided McNemar over the eight discordant pairs is 0.7265625, and repairing the
        # power interface may not move any of that.
        base = cell([rec(s, s - 86000 in (0, 1, 2, 8), trace='t.npz') for s in range(86000, 86150)],
                    node='eval_base')
        follow = cell([rec(s, s - 86000 in (3, 4, 5, 6, 7, 8), trace='t.npz') for s in range(86000, 86150)],
                      node='eval_follow', planned=150)
        registered = {'condition': 'home', 'eval_seed_base': 86000, 'eval_count': 150,
                      'identity': 'fixture-home-150ep', 'seeds': [4201, 4202], 'arms': ['d24'],
                      'paired_with': None, 'decision_rule': None, 'schedule_updates': None}
        base['config'] = dict(registered)
        follow['config'] = dict(registered)
        analysed = pf2.analyse(base, follow, 'home', 12)
        self.assertEqual(analysed['pairs']['pairs_used'], 150)
        self.assertEqual(analysed['pairs']['discordant_baseline_only'], 3)
        self.assertEqual(analysed['pairs']['discordant_followup_only'], 5)
        self.assertEqual(analysed['contrast']['mcnemar_exact_two_sided_p'], 0.7265625)
        sensitivity = analysed['contrast']['precision_sensitivity']
        self.assertTrue(sensitivity)
        for row in sensitivity:
            self.assertEqual(row['target_power'], 0.8,
                             'the sensitivity table must be computed for the declared power')
            self.assertEqual(row['alpha'], 0.05)
        pf2.apply_holm([analysed])
        self.assertEqual(analysed['contrast']['holm_family_size'], 1)
        self.assertEqual(analysed['contrast']['holm_adjusted_p'], 0.7265625)
        text = pf2.report([analysed], False, [], 'budget-coupled')
        self.assertIn('(target power 0.8, alpha 0.05, exact McNemar)', text)
        self.assertIn('Holm over the 1 analysed seed contrast', text)


class ContrastRoutingTests(unittest.TestCase):
    """E1 defect 2 regression: every PF-2 contrast must land in its own directory, earlier contrast
    output must be byte-identical after a later one runs, a repeat write must refuse, and the package
    index must list what is on disk - not only what a fixed name list expects."""

    def test_the_two_contrast_registries_agree(self):
        self.assertEqual(sorted(pf2.CONTRAST_RUNS), sorted(ev.PF2_CONTRASTS),
                         'pf2_paired validates one registry, pf_evidence routes the other; '
                         'they must never drift apart')

    def test_every_contrast_resolves_to_its_own_directory(self):
        paths = {name: ev.contrast_directory(name, package='.runtime/tmp/contrast_probe')
                 for name in ev.PF2_CONTRASTS}
        self.assertEqual(len({str(p) for p in paths.values()}), 4)
        for name, path in paths.items():
            self.assertEqual(path.parent.name, 'pf2')
            self.assertEqual(path.name, name)

    def test_a_unknown_or_escaping_destination_is_refused(self):
        with self.assertRaises(SystemExit):
            ev.contrast_directory('n8b_vs_n8a_typo', package='.runtime/tmp/contrast_probe')
        with self.assertRaises(SystemExit):
            ev.contrast_directory('schedule_S_minus_D', out='..\\somewhere_else')

    def test_a_pinned_contrast_refuses_other_cells(self):
        import argparse
        good = argparse.Namespace(baseline='runs/n8b_replicate_1000u_b10',
                                  followup='runs/n8b_replicate_4000u_b10',
                                  baseline_updates=1000, followup_updates=4000,
                                  seeds='4301,4302,4303,4304', arms='d24', condition='home')
        pf2.assert_contrast_arguments('new4_within_seed_recipe', good)
        wrong = argparse.Namespace(**{**vars(good), 'baseline': 'runs/n6d_highpower_b10',
                                      'followup': 'runs/n6f_d4000_b10', 'seeds': '4201,4202'})
        with self.assertRaises(SystemExit):
            pf2.assert_contrast_arguments('new4_within_seed_recipe', wrong)

    def test_a_named_contrast_refuses_another_arm_or_window(self):
        """Every registered contrast means d24 on home. A directory named for it must not hold a d8
        or a shifted-condition analysis, so the arm and the condition are pinned alongside the runs."""
        import argparse
        for name, spec in pf2.CONTRAST_RUNS.items():
            self.assertEqual((spec['arms'], spec['condition']), ('d24', 'home'),
                             f'{name} was registered as a d24 home contrast')
            base = argparse.Namespace(baseline='runs/' + spec['baseline'],
                                      followup='runs/' + spec['followup'],
                                      baseline_updates=spec['baseline_updates'],
                                      followup_updates=spec['followup_updates'],
                                      seeds=spec['seeds'], arms='d24', condition='home')
            pf2.assert_contrast_arguments(name, base)
            for field, value in (('arms', 'd8'), ('condition', 'joint_x_p020')):
                with self.assertRaises(SystemExit, msg=f'{name} accepted {field}={value}'):
                    pf2.assert_contrast_arguments(name, argparse.Namespace(**{**vars(base),
                                                                               field: value}))

    def test_an_unknown_contrast_is_refused_even_with_an_explicit_out(self):
        """The name used to be validated only where the default path was computed, so passing --out
        bypassed the check and let a typo mint a contrast directory."""
        with self.assertRaises(SystemExit):
            ev.contrast_directory('n8b_vs_n8a_typo', out='.runtime/tmp/contrast_probe/minted')
        # A genuinely one-off analysis is still available: no name, free destination.
        self.assertEqual(ev.contrast_directory(None, out='.runtime/tmp/contrast_probe/one_off').name,
                         'one_off')

    def test_two_contrasts_coexist_and_a_repeat_write_is_refused(self):
        with tempfile.TemporaryDirectory(dir=ev.ROOT / '.runtime') as tmp:
            package = Path(tmp)
            first = package / 'pf2' / 'schedule_S_minus_D'
            ev.prepare_out_dir(first, allow_existing=False, stage='pf2')
            ev.write_json(first / 'paired_validity_audit.json', {'contrast': 'schedule_S_minus_D'})
            bytes_before = (first / 'paired_validity_audit.json').read_bytes()
            second = package / 'pf2' / 'duration_F_minus_S'
            ev.prepare_out_dir(second, allow_existing=False, stage='pf2')
            ev.write_json(second / 'paired_validity_audit.json', {'contrast': 'duration_F_minus_S'})
            self.assertEqual((first / 'paired_validity_audit.json').read_bytes(), bytes_before,
                             'writing the second contrast must not touch the first')
            with self.assertRaises(SystemExit):
                ev.prepare_out_dir(first, allow_existing=False, stage='pf2')

    def test_the_index_lists_contrast_directories_and_unlisted_names(self):
        with tempfile.TemporaryDirectory(dir=ev.ROOT / '.runtime') as tmp:
            package = Path(tmp)
            first = package / 'pf2' / 'new4_within_seed_recipe'
            first.mkdir(parents=True)
            ev.write_json(first / 'paired_validity_audit.json', {'contrast': 'new4'})
            (package / 'pf2' / 'N8A_SCHEDULE_ISOLATED_B10_INTERPRETATION.md').write_text(
                'legacy name beside the fixed list', encoding='utf-8')
            index = ev.write_index(package).read_text(encoding='utf-8')
            self.assertIn('pf2/new4_within_seed_recipe/', index)
            self.assertIn('new4_within_seed_recipe/paired_validity_audit.json', index)
            self.assertIn('N8A_SCHEDULE_ISOLATED_B10_INTERPRETATION.md', index,
                          'a real file that is not on the fixed name list must not be invisible')

    def test_index_links_open_files_that_exist(self):
        """An index that names artifacts in inline code is a list, not a route into the package.

        Every link the generator emits is resolved against the package and required to exist, so a
        relative path that is right for one layout and wrong for another cannot survive.
        """
        import re
        with tempfile.TemporaryDirectory(dir=ev.ROOT / '.runtime') as tmp:
            package = Path(tmp)
            contrast = package / 'pf2' / 'new4_within_seed_recipe'
            contrast.mkdir(parents=True)
            ev.write_json(contrast / 'paired_validity_audit.json', {'contrast': 'new4'})
            ev.write_csv(contrast / 'paired_budget_contrasts.csv', [{'a': 1}], ['a'])
            (contrast / 'N8B_REPLICATE_4000U_B10_INTERPRETATION.md').write_text('n', encoding='utf-8')
            (package / 'FINAL_SYNTHESIS.md').write_text('s', encoding='utf-8')
            ev.write_json(package / 'CELL_COMPLETENESS.csv', {'rows': 1})
            index = ev.write_index(package, required=('FINAL_SYNTHESIS.md',)).read_text(encoding='utf-8')
            links = re.findall(r'\[[^\]]+\]\(([^)]+)\)', index)
            self.assertGreaterEqual(len(links), 5, 'the rendered index carries no usable links')
            for target in links:
                self.assertTrue((package / target).is_file(),
                                f'INDEX.md links to {target}, which is not in the package')
            self.assertNotIn('`not written`', index)
            self.assertIn('FINAL_SYNTHESIS.md', index, 'a root document must not be invisible')

    def test_index_distinguishes_an_absent_family_from_a_missing_output(self):
        """PF-4 now registers two studies' artifacts. A package holding only the N8-B matrix is
        complete, so the N7 names must not be reported as its gaps - while a required document this
        package was told to carry still is."""
        with tempfile.TemporaryDirectory(dir=ev.ROOT / '.runtime') as tmp:
            package = Path(tmp)
            (package / 'pf4').mkdir()
            (package / 'pf4' / 'N8B_CONTRAST_MATRIX.json').write_text('{}', encoding='utf-8')
            (package / 'pf4' / 'N8B_MATCHED_REPORT.md').write_text('r', encoding='utf-8')
            index = ev.write_index(package, required=('TEST_EVIDENCE.md',)).read_text(encoding='utf-8')
            self.assertNotIn('N7_CONTRAST_MATRIX.json', index,
                             'an N7 family with no file here is not this package\'s business')
            self.assertIn('N8B_CONTRAST_MATRIX.json', index)
            self.assertIn('TEST_EVIDENCE.md', index)
            self.assertIn('MISSING', index, 'a required document that is absent must be called out')
            self.assertIn('N8B_MATCHED_COMPARISONS.csv', index)
            self.assertIn('MISSING', index.split('N8B_MATCHED_COMPARISONS.csv')[1].splitlines()[0],
                          'a name in a family that IS present here must not be silently absent')

    def test_holm_matches_the_four_seed_table(self):
        # The four N8B within-seed raw p values, verified twice independently; Holm must reproduce
        # the adjusted family exactly.
        raw = [0.09228515625, 0.00022125244140625, 0.001312255859375, 1.049041748046875e-05]
        self.assertEqual(ev.holm_adjust(raw),
                         [0.09228515625, 0.000663757324, 0.002624511719, 4.196167e-05])


if __name__ == '__main__':
    unittest.main()
