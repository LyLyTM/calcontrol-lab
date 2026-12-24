import unittest
from fractions import Fraction as F

from calcontrol.core import (
    calendar_groups, census_calendar_vs_state, conformal_q,
    conformal_q_dist, coverage, drift_scales, evaluate_grouping,
    evaluate_grouping_expected, evaluate_noisy_state, flat_groups,
    mix, noisy_state_groups, optimal_q, partitions, phase_dists,
    profile_stability, quantile, sample_scores, score_dist,
    selection_bias_census, winkler, winkler_regret,
)


class TestDistributions(unittest.TestCase):
    def test_score_dist_normalised(self):
        for shape in ("uniform", "twopoint"):
            d = score_dist(F(3), shape)
            self.assertEqual(sum(d.values()), F(1))

    def test_mix_normalised(self):
        d = mix([(score_dist(F(1)), F(1)), (score_dist(F(4)), F(3))])
        self.assertEqual(sum(d.values()), F(1))

    def test_coverage_monotone(self):
        d = score_dist(F(2))
        covs = [coverage(d, F(k, 4)) for k in range(9)]
        self.assertEqual(covs, sorted(covs))
        self.assertEqual(covs[-1], F(1))

    def test_winkler_at_max_is_width(self):
        d = score_dist(F(2))
        self.assertEqual(winkler(d, F(2)), F(4))

    def test_optimal_q_beats_neighbours(self):
        d = score_dist(F(4), "twopoint")
        q = optimal_q(d)
        for other in d:
            self.assertLessEqual(winkler(d, q), winkler(d, other))

    def test_quantile(self):
        d = score_dist(F(16))  # support 0..16 step 1
        self.assertEqual(quantile(d, F(1, 2)), F(8))
        self.assertEqual(quantile(d, F(1)), F(16))

    def test_regret_zero_at_optimum(self):
        d = score_dist(F(2))
        total, _, _ = winkler_regret(d, optimal_q(d))
        self.assertEqual(total, F(0))

    def test_regret_split_sign(self):
        d = score_dist(F(2))
        q = optimal_q(d)
        self.assertGreater(winkler_regret(d, q / 2)[2], 0)
        self.assertGreater(winkler_regret(d, q * 2)[1], 0)


class TestConformal(unittest.TestCase):
    def test_conformal_q_index(self):
        scores = [F(i) for i in range(1, 20)]  # n=19, k=ceil(20*.9)=18
        self.assertEqual(conformal_q(scores), F(18))

    def test_conformal_q_capped_at_max(self):
        scores = [F(1), F(2), F(3)]
        self.assertEqual(conformal_q(scores), F(3))

    def test_sample_scores_deterministic(self):
        d = score_dist(F(2))
        self.assertEqual(sample_scores(d, 10), sample_scores(d, 10))
        self.assertEqual(len(sample_scores(d, 10)), 10)

    def test_q_dist_normalised(self):
        qd = conformal_q_dist(score_dist(F(2)), 20)
        self.assertEqual(sum(qd.values()), F(1))

    def test_coverage_guarantee_large_n(self):
        # exchangeable calibration/test: expected coverage >= 1-alpha
        # up to discreteness of the support
        dists = phase_dists([F(2)] * 4)
        cov, _, _, _ = evaluate_grouping_expected(
            dists, dists, calendar_groups(4, 4), 40)
        self.assertGreaterEqual(cov, F(9, 10))

    def test_tiny_n_coverage_dip(self):
        dists = phase_dists([F(1), F(1), F(2), F(2)])
        cov_small, _, _, _ = evaluate_grouping_expected(
            dists, dists, calendar_groups(4, 4), 3)
        cov_big, _, _, _ = evaluate_grouping_expected(
            dists, dists, calendar_groups(4, 4), 40)
        self.assertLess(cov_small, cov_big)


class TestGroupings(unittest.TestCase):
    def test_calendar_groups_partition(self):
        groups = calendar_groups(6, 3)
        self.assertEqual(sorted(h for g in groups for h in g),
                         list(range(6)))

    def test_partitions_count(self):
        # Stirling numbers S(6,3)=90, S(4,2)=7
        self.assertEqual(len(list(partitions(range(6), 3))), 90)
        self.assertEqual(len(list(partitions(range(4), 2))), 7)

    def test_partitions_are_partitions(self):
        for p in partitions(range(5), 2):
            self.assertEqual(sorted(h for b in p for h in b),
                             list(range(5)))

    def test_calendar_beats_flat_when_heterogeneous(self):
        dists = phase_dists([F(1), F(2), F(4), F(8)])
        _, w_flat, _, _ = evaluate_grouping_expected(
            dists, dists, flat_groups(4), 40)
        _, w_cal, _, _ = evaluate_grouping_expected(
            dists, dists, calendar_groups(4, 4), 40)
        self.assertLess(w_cal, w_flat)

    def test_flat_worst_phase_coverage_low(self):
        dists = phase_dists([F(1), F(2), F(4), F(8)])
        cov, _, covs, _ = evaluate_grouping_expected(
            dists, dists, flat_groups(4), 40)
        self.assertGreater(cov, F(9, 10))
        self.assertLess(min(covs), F(7, 10))

    def test_drift_hurts_calendar_not_flat(self):
        scales = [F(1), F(2), F(4), F(8)]
        cd = phase_dists(scales)
        test = phase_dists(drift_scales(scales, F(1)))
        cov_cal, w_cal, _, _ = evaluate_grouping_expected(
            cd, test, calendar_groups(4, 4), 40)
        cov_flat, w_flat, _, _ = evaluate_grouping_expected(
            cd, test, flat_groups(4), 40)
        self.assertLess(cov_cal, cov_flat)
        self.assertGreater(w_cal, w_flat)

    def test_noisy_state_worse_with_eps(self):
        dists = phase_dists([F(1), F(1), F(4), F(4)])
        ws = []
        for eps in [F(0), F(1, 10), F(1, 2)]:
            P = noisy_state_groups(4, 2, eps)
            ws.append(evaluate_noisy_state(dists, dists, P, 80)[1])
        self.assertLess(ws[0], ws[1])
        self.assertLess(ws[1], ws[2])

    def test_regime_state_wins_when_strong(self):
        m = F(3)
        dists = phase_dists([F(1) / m, m, F(2) / m, F(2) * m])
        w_cal = evaluate_grouping_expected(
            dists, dists, [(0, 1), (2, 3)], 40)[1]
        w_state = evaluate_grouping_expected(
            dists, dists, [(0, 2), (1, 3)], 40)[1]
        self.assertLess(w_state, w_cal)

    def test_shift_hurts(self):
        scales = [F(1), F(2), F(4), F(8)]
        cd = phase_dists(scales)
        test = [cd[(h + 1) % 4] for h in range(4)]
        cov, _, _, _ = evaluate_grouping_expected(
            cd, test, calendar_groups(4, 4), 40)
        self.assertLess(cov, F(7, 10))

    def test_boundary_alignment_matters(self):
        dists = phase_dists([F(1), F(4), F(4), F(1)])
        w_cal = evaluate_grouping_expected(
            dists, dists, [(0, 1), (2, 3)], 40)[1]
        w_shift = evaluate_grouping_expected(
            dists, dists, [(3, 0), (1, 2)], 40)[1]
        self.assertLess(w_shift, w_cal)

    def test_evaluate_grouping_stratified(self):
        dists = phase_dists([F(1), F(4)])
        calib = [sample_scores(d, 40) for d in dists]
        cov, w, covs, qs = evaluate_grouping(
            calib, dists, calendar_groups(2, 2))
        self.assertEqual(len(covs), 2)
        self.assertLess(qs[0], qs[1])


class TestProfilesAndCensus(unittest.TestCase):
    def test_drift_endpoints(self):
        scales = [F(1), F(2), F(4)]
        self.assertEqual(drift_scales(scales, F(0)), scales)
        self.assertEqual(drift_scales(scales, F(1)),
                         list(reversed(scales)))

    def test_stability_of_identical(self):
        scales = [F(1), F(2), F(4)]
        self.assertEqual(profile_stability(scales, scales), F(1))

    def test_census_calendar_beats_flat_mostly(self):
        s = census_calendar_vs_state(n_profiles=20)
        self.assertGreater(s["cal_beats_flat"], 15)
        self.assertLess(s["cal_wink"], s["flat_wink"])

    def test_selection_bias_inflates(self):
        s = selection_bias_census(n_settings=40)
        overall = F(s["overall_wins"], s["n"])
        self.assertGreaterEqual(s["posthoc_rate"], overall)


if __name__ == "__main__":
    unittest.main()
